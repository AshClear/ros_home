"""
Innovation 2: Semantic Memory Map & Dynamic Person Priority Search.
Continuously records sightings of person_A..E across the 5 apartment regions and predicts
the highest-probability search order to minimize end-to-end delivery latency.
"""

import json
import os
import time
from typing import Dict, List, Optional, Tuple

ALL_REGIONS = ['dining_room', 'living_room', 'kitchen', 'balcony', 'bedroom']

REGION_CN = {
    'living_room': '客厅',
    'dining_room': '餐厅',
    'bedroom': '卧室',
    'kitchen': '厨房',
    'balcony': '阳台',
}


def classify_region(x: float, y: float) -> str:
    """Maps world/map (x, y) coordinates to one of the 5 apartment functional regions."""
    if x < 4.15:
        return 'bedroom'
    if y < 1.85 and x < 12.0:
        return 'balcony'
    if x >= 12.0 and y <= 5.05:
        return 'kitchen'
    if x >= 9.15:
        return 'dining_room'
    return 'living_room'


class SemanticMemoryMap:
    def __init__(self, store_path: Optional[str] = None):
        self.store_path = store_path or os.path.expanduser('~/.home_robot_semantic_memory.json')
        self.data: Dict[str, Dict] = {}
        self._load()

    def _load(self):
        if os.path.isfile(self.store_path):
            try:
                with open(self.store_path, 'r', encoding='utf-8') as f:
                    self.data = json.load(f)
                return
            except Exception:
                pass
        self.data = {}

    def save(self):
        try:
            with open(self.store_path, 'w', encoding='utf-8') as f:
                json.dump(self.data, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def record_sighting(self, person_name: str, map_xy: Tuple[float, float]):
        region = classify_region(map_xy[0], map_xy[1])
        now = time.time()
        entry = self.data.setdefault(person_name, {
            'region_counts': {},
            'last_region': None,
            'last_pos': None,
            'last_seen': 0.0,
        })
        # Throttle count increment to once per 3 seconds per person
        if now - entry.get('last_seen', 0.0) >= 3.0 or entry.get('last_region') != region:
            rc = entry['region_counts']
            rc[region] = rc.get(region, 0) + 1
            entry['last_region'] = region
            entry['last_pos'] = [round(map_xy[0], 2), round(map_xy[1], 2)]
            entry['last_seen'] = now
            self.save()

    def get_priority_search_order(
        self,
        person_name: str,
        hint_region: Optional[str] = None,
    ) -> List[str]:
        """Returns all 5 regions sorted by descending probability/recency for person_name."""
        scores = {r: 0.0 for r in ALL_REGIONS}
        # Slight distance prior from dining_room (where robot starts searching after grasping)
        base_priors = {
            'dining_room': 0.50,
            'kitchen': 0.40,
            'living_room': 0.35,
            'balcony': 0.25,
            'bedroom': 0.20,
        }
        for r, p in base_priors.items():
            scores[r] += p

        entry = self.data.get(person_name)
        if entry:
            rc = entry.get('region_counts', {})
            total = max(1, sum(rc.values()))
            for r, cnt in rc.items():
                if r in scores:
                    scores[r] += 3.0 * (cnt / total)
            last_r = entry.get('last_region')
            if last_r in scores:
                age_min = (time.time() - entry.get('last_seen', 0.0)) / 60.0
                recency_boost = max(0.2, 2.5 * (0.5 ** (age_min / 10.0)))
                scores[last_r] += recency_boost

        if hint_region in scores:
            scores[hint_region] += 10.0

        return sorted(ALL_REGIONS, key=lambda r: scores[r], reverse=True)

    def summarize_person(self, person_name: Optional[str] = None) -> str:
        if person_name:
            entry = self.data.get(person_name)
            if not entry or not entry.get('last_region'):
                return f'语义记忆库中暂未记录到 {person_name} 的历史位置，我可以在巡检时自动记住。'
            lr = REGION_CN.get(entry['last_region'], entry['last_region'])
            rc = entry.get('region_counts', {})
            top_r = max(rc, key=rc.get) if rc else entry['last_region']
            top_cn = REGION_CN.get(top_r, top_r)
            return f'根据语义记忆地图，{person_name} 最近出现在【{lr}】（坐标 {entry["last_pos"]}），最常活动区域为【{top_cn}】。'

        if not self.data:
            return '当前语义记忆地图为空，完成巡检或递送任务后将自动建立人物区域记忆。'
        parts = []
        for p, e in sorted(self.data.items()):
            lr = REGION_CN.get(e.get('last_region', ''), '未知')
            parts.append(f'{p}: 最近在{lr}')
        return '语义记忆地图记录：' + '；'.join(parts) + '。'
