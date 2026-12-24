#!/usr/bin/env python3
"""
Interactive Chinese Text & Voice (ASR/TTS) User Interface Node (Innovation 1).
- Publishes user instructions to /user/command
- Subscribes to /robot/speech and speaks via espeak-ng/spd-say (if installed) + prints cleanly
- Supports optional voice microphone input if SpeechRecognition + PyAudio are available in the VM
"""

import shutil
import subprocess
import threading
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class UserInterfaceNode(Node):
    def __init__(self):
        super().__init__('user_interface')
        self.declare_parameter('enable_tts', True)
        self.enable_tts = bool(self.get_parameter('enable_tts').value)
        self.tts_bin = shutil.which('espeak-ng') or shutil.which('spd-say') or shutil.which('espeak')

        self.cmd_pub = self.create_publisher(String, '/user/command', 10)
        self.create_subscription(String, '/robot/speech', self._speech_cb, 10)
        self.get_logger().info(
            f'UserInterface ready! TTS={"enabled (" + self.tts_bin + ")" if (self.enable_tts and self.tts_bin) else "console-only"}'
        )

    def _speech_cb(self, msg: String):
        text = msg.data.strip()
        print(f'\n[机器人播报] {text}\n> ', end='', flush=True)
        if self.enable_tts and self.tts_bin:
            try:
                if 'espeak' in self.tts_bin:
                    subprocess.Popen([self.tts_bin, '-v', 'zh', text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    subprocess.Popen([self.tts_bin, text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                pass

    def send_command(self, text: str):
        msg = String()
        msg.data = text
        self.cmd_pub.publish(msg)

    def try_voice_input(self) -> str:
        try:
            import speech_recognition as sr
            r = sr.Recognizer()
            with sr.Microphone() as src:
                print('[语音采集] 请说中文指令（约5秒）...')
                audio = r.listen(src, timeout=5, phrase_time_limit=8)
            text = r.recognize_google(audio, language='zh-CN')
            print(f'[语音识别结果] {text}')
            return text
        except Exception as e:
            print(f'[语音不可用] {e}，请直接输入中文文本指令。')
            return ''


def main(args=None):
    rclpy.init(args=args)
    node = UserInterfaceNode()
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    print('============================================================')
    print('  家庭服务机器人中文交互终端 (DeepSeek 大模型驱动)')
    print('  示例指令:')
    print('    - 将餐桌上的苹果拿给人物D')
    print('    - 把黄色长条水果拿给穿蓝衣服的男生  (创新点1: 模糊语义消歧)')
    print('    - 拿个水果给人物A                  (创新点1: 多轮澄清问答)')
    print('    - 人物A刚才在哪里？                (创新点2: 语义记忆查询)')
    print('  输入 "v" 启动语音输入，输入 "q" 退出')
    print('============================================================')

    try:
        while rclpy.ok():
            text = input('> ').strip()
            if not text:
                continue
            if text.lower() in ('q', 'quit', 'exit'):
                break
            if text.lower() == 'v':
                text = node.try_voice_input().strip()
                if not text:
                    continue
            node.send_command(text)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
