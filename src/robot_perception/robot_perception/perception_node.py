#!/usr/bin/env python3
"""
Real-time RGB-D Fruit & Person Perception Node (ROS 2 Humble).
- Supports trained YOLOv8/YOLOv11 (.pt via ultralytics OR .onnx via cv2.dnn/onnxruntime)
- Automatic calibrated HSV + RGB-D geometry fallback so full pipeline works even before YOLO training
- Computes 3D coordinates in base_footprint & map via depth image + TF2
- Innovation 3: Visual Grasp Verification (detects whether fruit is held near gripper ROI)
"""

import json
import math
import os
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String, Bool
from geometry_msgs.msg import PointStamped
import tf2_ros
import tf2_geometry_msgs  # noqa: F401


CLASS_NAMES = [
    'apple', 'orange', 'banana', 'pear', 'grape',
    'person_A', 'person_B', 'person_C', 'person_D', 'person_E',
]
FRUIT_SET = {'apple', 'orange', 'banana', 'pear', 'grape'}
PERSON_SET = {'person_A', 'person_B', 'person_C', 'person_D', 'person_E'}

# Calibrated HSV ranges for Gazebo Classic lighting (used only when no YOLO weights exist yet)
HSV_COLOR_RULES = {
    # Fruits (small objects at close range ~0.3-1.4m, near tabletop height)
    'apple':  [((0, 130, 80), (8, 255, 255)), ((172, 130, 80), (180, 255, 255))],
    'orange': [((10, 150, 100), (22, 255, 255))],
    'banana': [((24, 130, 110), (35, 255, 255))],
    'pear':   [((38, 100, 90), (65, 255, 255))],
    'grape':  [((132, 90, 50), (160, 255, 255))],
    # Humans (tall objects at 0.4-5.0m, distinct torso shirt colors)
    'person_A': [((100, 120, 70), (126, 255, 255))],   # Royal blue
    'person_B': [((0, 130, 75), (8, 255, 255)), ((172, 130, 75), (180, 255, 255))],  # Crimson red
    'person_C': [((22, 130, 100), (34, 255, 255))],    # Bright yellow
    'person_D': [((52, 110, 60), (84, 255, 255))],     # Emerald green
    'person_E': [((132, 80, 60), (160, 255, 255))],    # Violet purple
}


class PerceptionNode(Node):
    def __init__(self):
        super().__init__('perception_node')

        pkg_share = get_package_share_directory('robot_perception')
        default_pt = os.path.join(pkg_share, 'weights', 'best.pt')
        default_onnx = os.path.join(pkg_share, 'weights', 'best.onnx')

        self.declare_parameter('weights_path', default_pt)
        self.declare_parameter('onnx_path', default_onnx)
        self.declare_parameter('conf_threshold', 0.45)
        self.declare_parameter('person_conf_threshold', 0.32)
        self.declare_parameter('use_fallback_if_missing', True)
        self.declare_parameter('publish_debug_image', True)
        self.declare_parameter('process_rate_hz', 2.5)
        self.declare_parameter('opencv_num_threads', 2)

        # Limit OpenCV thread pool so DNN inference inside VM never starves Gazebo/AMCL/Nav2
        cv2.setNumThreads(max(1, int(self.get_parameter('opencv_num_threads').value)))

        self.conf_th = float(self.get_parameter('conf_threshold').value)
        self.person_conf_th = float(self.get_parameter('person_conf_threshold').value)
        self.publish_debug = bool(self.get_parameter('publish_debug_image').value)
        self.min_period = 1.0 / max(1.0, float(self.get_parameter('process_rate_hz').value))
        self.last_proc_wall = 0.0

        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.fx = self.fy = self.cx = self.cy = None
        self.depth_img = None
        self.cam_frame = 'camera_color_optical_frame'

        self.backend = 'hsv_fallback'
        self.yolo_model = None
        self.onnx_net = None
        self._load_detector(
            str(self.get_parameter('weights_path').value),
            str(self.get_parameter('onnx_path').value),
        )

        self.det_pub = self.create_publisher(String, '/perception/detections', 10)
        self.debug_pub = self.create_publisher(Image, '/perception/debug_image', 5)
        self.grasp_ok_pub = self.create_publisher(Bool, '/perception/grasp_verified', 10)

        self.create_subscription(CameraInfo, '/camera/camera_info', self._info_cb, 10)
        self.create_subscription(Image, '/camera/depth/image_raw', self._depth_cb, qos_profile_sensor_data)
        self.create_subscription(Image, '/camera/image_raw', self._rgb_cb, qos_profile_sensor_data)

        self.get_logger().info(f'PerceptionNode ready. Backend={self.backend}, conf={self.conf_th}')

    def _load_detector(self, pt_path: str, onnx_path: str):
        if os.path.isfile(pt_path):
            try:
                from ultralytics import YOLO
                self.yolo_model = YOLO(pt_path)
                self.backend = 'ultralytics_pt'
                self.get_logger().info(f'Loaded YOLOv8 PyTorch weights: {pt_path}')
                return
            except Exception as e:
                self.get_logger().warn(f'Ultralytics load failed ({e}), checking ONNX...')
        if os.path.isfile(onnx_path):
            try:
                self.onnx_net = cv2.dnn.readNetFromONNX(onnx_path)
                self.backend = 'opencv_onnx'
                self.get_logger().info(f'Loaded YOLOv8 ONNX weights via OpenCV DNN: {onnx_path}')
                return
            except Exception as e:
                self.get_logger().warn(f'ONNX load failed ({e}), using HSV+Depth fallback.')
        self.get_logger().warn(
            'No trained YOLO weights found yet in robot_perception/weights/. '
            'Running in calibrated HSV+RGB-D fallback mode until best.pt / best.onnx is provided.'
        )

    def _info_cb(self, msg: CameraInfo):
        self.fx = msg.k[0]
        self.fy = msg.k[4]
        self.cx = msg.k[2]
        self.cy = msg.k[5]
        if msg.header.frame_id:
            self.cam_frame = msg.header.frame_id

    def _depth_cb(self, msg: Image):
        try:
            self.depth_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception:
            pass

    def _estimate_depth(self, x1, y1, x2, y2, percentile=50.0):
        if self.depth_img is None:
            return None
        h, w = self.depth_img.shape[:2]
        cx = int(0.5 * (x1 + x2))
        cy = int(0.5 * (y1 + y2))
        rx = max(3, int(0.15 * (x2 - x1)))
        ry = max(3, int(0.15 * (y2 - y1)))
        patch = self.depth_img[max(0, cy - ry):min(h, cy + ry), max(0, cx - rx):min(w, cx + rx)]
        if patch.size == 0:
            return None
        vals = patch.astype(np.float32)
        if self.depth_img.dtype == np.uint16:
            vals = vals / 1000.0
        valid = vals[np.isfinite(vals) & (vals > 0.16) & (vals < 8.5)]
        if valid.size == 0:
            return None
        return float(np.percentile(valid, percentile))

    def _deproject_and_transform(self, u, v, depth_m, stamp):
        if self.fx is None or depth_m is None:
            return None, None
        x_opt = (u - self.cx) * depth_m / self.fx
        y_opt = (v - self.cy) * depth_m / self.fy
        z_opt = depth_m

        pt = PointStamped()
        pt.header.frame_id = self.cam_frame
        pt.header.stamp = stamp
        pt.point.x = float(x_opt)
        pt.point.y = float(y_opt)
        pt.point.z = float(z_opt)

        pos_base = None
        pos_map = None
        try:
            tf_base = self.tf_buffer.lookup_transform(
                'base_footprint', self.cam_frame, rclpy.time.Time(), timeout=Duration(seconds=0.05)
            )
            p_b = tf2_geometry_msgs.do_transform_point(pt, tf_base)
            pos_base = [round(p_b.point.x, 3), round(p_b.point.y, 3), round(p_b.point.z, 3)]
        except Exception:
            pass
        try:
            tf_map = self.tf_buffer.lookup_transform(
                'map', self.cam_frame, rclpy.time.Time(), timeout=Duration(seconds=0.05)
            )
            p_m = tf2_geometry_msgs.do_transform_point(pt, tf_map)
            pos_map = [round(p_m.point.x, 3), round(p_m.point.y, 3), round(p_m.point.z, 3)]
        except Exception:
            pass
        return pos_base, pos_map

    def _detect_yolo_pt(self, bgr):
        results = self.yolo_model.predict(bgr, conf=self.conf_th, verbose=False)
        dets = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)
                dets.append((name, conf, x1, y1, x2, y2))
        return dets

    def _detect_onnx(self, bgr):
        h0, w0 = bgr.shape[:2]
        inp_size = 640
        # Ultralytics-compatible letterbox resize (preserves 16:9 aspect ratio with 114 gray padding)
        r = min(inp_size / float(w0), inp_size / float(h0))
        nw, nh = int(round(w0 * r)), int(round(h0 * r))
        left = (inp_size - nw) // 2
        top = (inp_size - nh) // 2
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((inp_size, inp_size, 3), 114, dtype=np.uint8)
        canvas[top:top + nh, left:left + nw] = resized

        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (inp_size, inp_size), swapRB=True, crop=False)
        self.onnx_net.setInput(blob)
        out = self.onnx_net.forward()[0]  # shape: (4 + nc, 8400) for YOLOv8
        if out.shape[0] < out.shape[1]:
            out = out.T

        min_th = min(self.conf_th, self.person_conf_th)
        cls_scores_all = out[:, 4:]
        cids = np.argmax(cls_scores_all, axis=1)
        confs = cls_scores_all[np.arange(len(cids)), cids]
        keep = np.where(confs >= min_th)[0]

        boxes, scores, class_ids = [], [], []
        for idx in keep:
            cid = int(cids[idx])
            conf = float(confs[idx])
            name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid)
            req_th = self.person_conf_th if name in PERSON_SET else self.conf_th
            if conf < req_th:
                continue
            row = out[idx]
            cx = (float(row[0]) - left) / r
            cy = (float(row[1]) - top) / r
            bw = float(row[2]) / r
            bh = float(row[3]) / r
            x1 = int(cx - bw / 2.0)
            y1 = int(cy - bh / 2.0)
            boxes.append([x1, y1, int(bw), int(bh)])
            scores.append(conf)
            class_ids.append(cid)

        dets = []
        if boxes:
            idxs = cv2.dnn.NMSBoxes(boxes, scores, min_th, 0.45)
            for i in np.array(idxs).flatten():
                x1, y1, bw, bh = boxes[i]
                name = CLASS_NAMES[class_ids[i]] if class_ids[i] < len(CLASS_NAMES) else str(class_ids[i])
                dets.append((name, scores[i], max(0, x1), max(0, y1), min(w0 - 1, x1 + bw), min(h0 - 1, y1 + bh)))
        return dets

    def _detect_hsv_fallback(self, bgr, stamp):
        """Calibrated color + physical 3D size/height classifier (half-res for low VM CPU load)."""
        h_img, w_img = bgr.shape[:2]
        small = cv2.resize(bgr, (w_img // 2, h_img // 2), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hs, ws = small.shape[:2]
        dets = []

        color_groups = [
            ('red',    HSV_COLOR_RULES['apple'],  'apple',  'person_B'),
            ('orange', HSV_COLOR_RULES['orange'], 'orange', None),
            ('yellow', HSV_COLOR_RULES['banana'], 'banana', 'person_C'),
            ('green',  [((38, 90, 55), (86, 255, 255))], 'pear', 'person_D'),
            ('purple', HSV_COLOR_RULES['grape'],  'grape',  'person_E'),
            ('blue',   HSV_COLOR_RULES['person_A'], None,   'person_A'),
        ]

        for _, ranges, fruit_cls, person_cls in color_groups:
            mask = np.zeros((hs, ws), dtype=np.uint8)
            for lo, hi in ranges:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 110:
                    continue
                x, y, bw, bh = cv2.boundingRect(cnt)
                # Map half-res bbox back to full 1280x720 coordinates
                x1, y1, x2, y2 = x * 2, y * 2, (x + bw) * 2, (y + bh) * 2
                bw_full, bh_full = x2 - x1, y2 - y1
                depth_m = self._estimate_depth(x1, y1, x2, y2)
                if depth_m is None or self.fx is None:
                    continue
                phys_w = bw_full * depth_m / self.fx
                phys_h = bh_full * depth_m / self.fy
                pos_b, _ = self._deproject_and_transform(x1 + bw_full * 0.5, y1 + bh_full * 0.5, depth_m, stamp)
                z_base = pos_b[2] if pos_b is not None else 0.8

                cls_name = None
                conf = 0.88
                if fruit_cls and phys_w < 0.22 and phys_h < 0.20 and 0.60 <= z_base <= 0.90 and depth_m < 1.15:
                    cls_name = fruit_cls
                    conf = 0.92
                elif person_cls and (phys_w >= 0.22 or phys_h >= 0.24) and z_base >= 0.72 and depth_m <= 6.5:
                    cls_name = person_cls
                    y1 = max(0, y1 - int(bh_full * 0.6))
                    y2 = min(h_img - 1, y2 + int(bh_full * 1.1))
                    conf = 0.93

                if cls_name:
                    dets.append((cls_name, conf, x1, y1, x2, y2))
        return dets

    def _rgb_cb(self, msg: Image):
        now_wall = time.perf_counter()
        if (now_wall - self.last_proc_wall) < self.min_period:
            return
        self.last_proc_wall = now_wall
        t0 = now_wall
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            return

        if self.backend == 'ultralytics_pt':
            raw_dets = self._detect_yolo_pt(bgr)
        elif self.backend == 'opencv_onnx':
            raw_dets = self._detect_onnx(bgr)
        else:
            raw_dets = self._detect_hsv_fallback(bgr, msg.header.stamp)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        output = []
        grasp_fruit_detected = False

        emit_debug = self.publish_debug and self.debug_pub.get_subscription_count() > 0
        for name, conf, x1, y1, x2, y2 in raw_dets:
            category = 'fruit' if name in FRUIT_SET else ('person' if name in PERSON_SET else 'other')
            depth_m = self._estimate_depth(x1, y1, x2, y2, percentile=25.0 if category == 'person' else 50.0)
            u = 0.5 * (x1 + x2)
            v = 0.5 * (y1 + y2)
            pos_base, pos_map = self._deproject_and_transform(u, v, depth_m, msg.header.stamp)

            item = {
                'class_name': name,
                'category': category,
                'confidence': round(float(conf), 3),
                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                'distance_m': round(depth_m, 3) if depth_m is not None else None,
                'pos_base': pos_base,
                'pos_map': pos_map,
                'inference_ms': round(elapsed_ms, 2),
            }
            output.append(item)

            # Innovation 3: check if fruit is visually verified close in front of robot gripper
            if category == 'fruit' and pos_base is not None:
                if 0.15 <= pos_base[0] <= 0.72 and abs(pos_base[1]) <= 0.25 and pos_base[2] >= 0.65:
                    grasp_fruit_detected = True

            if emit_debug:
                color = (0, 220, 0) if category == 'fruit' else (255, 140, 0)
                cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)
                dist_txt = f'{depth_m:.2f}m' if depth_m is not None else '?'
                label = f'{name} {conf:.2f} ({dist_txt})'
                cv2.putText(bgr, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        payload = {
            'stamp': msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            'backend': self.backend,
            'inference_ms': round(elapsed_ms, 2),
            'detections': output,
        }
        out_msg = String()
        out_msg.data = json.dumps(payload, ensure_ascii=False)
        self.det_pub.publish(out_msg)

        grasp_msg = Bool()
        grasp_msg.data = grasp_fruit_detected
        self.grasp_ok_pub.publish(grasp_msg)

        if emit_debug:
            cv2.putText(
                bgr,
                f'Backend: {self.backend} | {elapsed_ms:.1f} ms | Detections: {len(output)}',
                (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
            )
            dbg_msg = self.bridge.cv2_to_imgmsg(bgr, encoding='bgr8')
            dbg_msg.header = msg.header
            self.debug_pub.publish(dbg_msg)


def main(args=None):
    rclpy.init(args=args)
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
