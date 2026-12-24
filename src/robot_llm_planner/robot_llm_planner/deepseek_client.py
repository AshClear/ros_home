"""
DeepSeek Cloud API Task Planner Client (with Innovation 1 Multi-Turn Clarification & Fuzzy Attribute Reasoning).
Uses standard Python urllib.request (zero third-party HTTP SDK dependency conflicts).
Defaults to `deepseek-flash` with configurable thinking level (`low` or `off`/`none`).
Reads DEEPSEEK_API_KEY from environment or passed api_key; falls back cleanly to local Chinese rule parser if offline.
"""

import json
import os
import re
import urllib.request
import urllib.error
from typing import Dict, List, Optional, Any

VALID_FRUITS = {'apple', 'orange', 'banana', 'pear', 'grape'}
VALID_PERSONS = {'person_A', 'person_B', 'person_C', 'person_D', 'person_E'}
VALID_REGIONS = {'living_room', 'dining_room', 'bedroom', 'kitchen', 'balcony'}
VALID_ACTIONS = {'navigate', 'detect_and_grasp', 'search_person', 'follow_and_place'}

SYSTEM_PROMPT = """你是部署在 ROS 2 家庭服务机器人上的中文任务规划与多轮对话智能体。
你的核心职责：理解用户的自然语言中文指令（含模糊视觉外貌描述、口语化表达、多轮补全信息），严格输出可被机器人执行器直接解析的合法 JSON 对象。

【一、家庭场景与锚点】
家庭共有 5 个功能区域：
- living_room（客厅）
- dining_room（餐厅，内有餐桌，锚点 dining_table_dock，餐桌上放置 5 种水果）
- bedroom（卧室）
- kitchen（厨房，机器人初始待命点，锚点 kitchen_home）
- balcony（阳台）

【二、餐桌 5 种可抓取水果档案】
- apple：苹果（红色圆形水果，红苹果）
- orange：橘子/橙子/柑橘（橙色圆形水果）
- banana：香蕉（黄色弯曲长条水果）
- pear：梨/梨子/鸭梨/香梨（绿色/黄绿色梨形水果，是餐桌上唯一的绿色水果）
- grape：葡萄（紫色成串水果，不是绿色）

【三、家庭 5 名人物外貌衣着档案（Gazebo 写实模型）】
- person_A：人物A（高个男性，1.80m，黑短发，穿蓝色T恤、蓝色牛仔裤）
- person_B：人物B（中等身高女性，1.65m，黑长发，穿红色连衣裙、拎手提包）
- person_C：人物C（较矮女性，1.55m，棕色马尾辫，穿黄色T恤、蓝色牛仔裤、运动鞋）
- person_D：人物D（偏壮男性，1.75m，灰黑短发，穿绿色T恤、棕色七分裤、手里拿着手机）
- person_E：人物E（较高女性，1.70m，黑短发，穿紫色连衣裙、黑皮鞋、手持平板/记事本）

【四、输出 JSON 严格 Schema】
必须且仅输出一个合法 JSON 对象，字段齐全，禁止输出任何 JSON 之外的解释或 Markdown：
{
  "intent": "deliver_fruit" | "query_memory" | "return_kitchen" | "patrol" | "unknown",
  "status": "ready" | "need_clarification",
  "fruit": "apple" | "orange" | "banana" | "pear" | "grape" | null,
  "target_person": "person_A" | "person_B" | "person_C" | "person_D" | "person_E" | null,
  "hint_region": "living_room" | "dining_room" | "bedroom" | "kitchen" | "balcony" | null,
  "clarification_question": "当 status=need_clarification 时的礼貌中文追问，否则为 null",
  "reply_speech": "机器人语音播报的简洁自然中文回复（不超过40字）",
  "plan": [
    {"step": 1, "action": "navigate", "target": "dining_table_dock"},
    {"step": 2, "action": "detect_and_grasp", "fruit": "<fruit>"},
    {"step": 3, "action": "search_person", "person": "<target_person>", "hint_region": "<hint_region或null>"},
    {"step": 4, "action": "follow_and_place", "person": "<target_person>", "max_distance_m": 0.5},
    {"step": 5, "action": "navigate", "target": "kitchen_home"}
  ]
}

【五、核心推理与决策规则】
1. 模糊视觉/外貌属性消歧：当用户使用颜色、形状、性别、身高、发型、衣着或手持物品指代水果或人物时（如“黄色长条水果”→banana，“拿手机穿绿衣服的男生”→person_D，“穿红裙拎包的女生”→person_B，“扎马尾穿黄T恤的女生”→person_C，“穿紫裙拿平板的女生”→person_E，“穿蓝T恤的高个男生”→person_A），必须推理出唯一精确的英文 ID，并设 status="ready"。
2. 区分取物地点与目标人物所在区域（关键）：用户说“把餐桌上的苹果拿给人物D”或“去餐厅拿香蕉给人物C”时，“餐桌/餐厅”只是取水果的位置，不是人物所在位置，此时 hint_region 必须为 null；仅当用户明确说明目标人物在某区域时（如“客厅里的人物A”、“送到阳台给人物E”、“餐厅里的人物B”），才将对应英文区域名填入 hint_region。
3. 多轮澄清（缺省槽位检测与历史合并）：
   - 若用户意图为递送水果（deliver_fruit），但结合完整对话历史仍缺少 fruit 或 target_person（例如“帮我拿个水果给人物D”缺水果、“把餐桌上的苹果拿过去”缺人物），必须设 status="need_clarification"，plan=[]，并在 clarification_question 中明确礼貌地追问缺失项（列出可选水果或人物A~E）。
   - 若上一轮处于澄清状态，本轮用户补充了缺失的水果或人物，必须融合历史轮次信息补全 fruit 与 target_person，设 status="ready" 并输出完整 5 步 plan。
4. 语义记忆查询（query_memory）：当用户询问某位人物或大家刚才/常在哪个房间、位置记录时，设 intent="query_memory"，status="ready"，plan=[]；若问特定人物则填 target_person，问大家则 target_person=null。
5. 返回待命（return_kitchen）：当用户明确要求回厨房/返航/待命且不含递送水果意图时，设 intent="return_kitchen"，status="ready"，plan=[{"step": 1, "action": "navigate", "target": "kitchen_home"}]。
6. 动作白名单：plan 中的 action 仅允许从 ["navigate", "detect_and_grasp", "search_person", "follow_and_place"] 选取，且 deliver_fruit 就绪时必须严格包含上述 5 步。

【六、参考示例】
示例1 输入：“把黄色长条水果拿给拿手机的男生”
输出：{"intent":"deliver_fruit","status":"ready","fruit":"banana","target_person":"person_D","hint_region":null,"clarification_question":null,"reply_speech":"收到！我这就去餐桌拿香蕉递送给人物D。","plan":[{"step":1,"action":"navigate","target":"dining_table_dock"},{"step":2,"action":"detect_and_grasp","fruit":"banana"},{"step":3,"action":"search_person","person":"person_D","hint_region":null},{"step":4,"action":"follow_and_place","person":"person_D","max_distance_m":0.5},{"step":5,"action":"navigate","target":"kitchen_home"}]}

示例2 输入：“帮我拿个水果给人物D”
输出：{"intent":"deliver_fruit","status":"need_clarification","fruit":null,"target_person":"person_D","hint_region":null,"clarification_question":"请问您想给人物D拿餐桌上的哪种水果呢？（苹果、橘子、香蕉、梨或葡萄）","reply_speech":"请问您想给人物D拿哪种水果？","plan":[]}

示例3 输入：“人物A刚才在哪个房间？”
输出：{"intent":"query_memory","status":"ready","fruit":null,"target_person":"person_A","hint_region":null,"clarification_question":null,"reply_speech":"好的，我来为您查询人物A的语义记忆位置。","plan":[]}
"""


def extract_api_key(raw: Optional[str]) -> str:
    """Extracts a clean `sk-...` token from raw input or strings like `ds search api sk-...`."""
    if not raw:
        return ''
    text = raw.strip()
    m = re.search(r'sk-[A-Za-z0-9_-]+', text)
    return m.group(0) if m else text


def load_api_key_from_file(path: Optional[str]) -> str:
    if not path or not os.path.isfile(path):
        return ''
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return extract_api_key(f.read())
    except Exception:
        return ''


class DeepSeekPlanner:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = 'https://api.deepseek.com/chat/completions',
        model: str = 'deepseek-flash',
        thinking_level: str = 'low',
        timeout_sec: float = 20.0,
    ):
        resolved_key = extract_api_key(api_key) or extract_api_key(os.environ.get('DEEPSEEK_API_KEY', ''))
        if not resolved_key:
            resolved_key = load_api_key_from_file(os.environ.get('DEEPSEEK_API_FILE', ''))
        self.api_key = resolved_key
        self.base_url = base_url
        self.model = model
        self.thinking_level = self._normalize_thinking_level(thinking_level)
        self.timeout_sec = timeout_sec
        self.history: List[Dict[str, str]] = []
        self.last_usage: Dict[str, Any] = {}
        self.last_reasoning_len: int = 0

    @staticmethod
    def _normalize_thinking_level(level: Optional[str]) -> str:
        val = (level or 'low').strip().lower()
        if val in ('off', 'none', 'disabled', 'false', '0'):
            return 'off'
        if val in ('low', 'minimal'):
            return 'low'
        return 'low'

    def reset_conversation(self):
        self.history.clear()

    def plan_instruction(self, user_text: str) -> Dict[str, Any]:
        """Parses a Chinese instruction (supporting multi-turn history) via DeepSeek API with local fallback."""
        self.history.append({'role': 'user', 'content': user_text})
        # Keep conversation window compact
        if len(self.history) > 8:
            self.history = self.history[-8:]

        result = None
        used_source = 'fallback_rule'
        self.last_usage = {}
        self.last_reasoning_len = 0
        if self.api_key:
            try:
                result = self._call_deepseek_api()
                used_source = f'deepseek_api({self.model}:{self.thinking_level})'
            except Exception as e:
                result = self._fallback_parse(' '.join(m['content'] for m in self.history if m['role'] == 'user'))
                result['api_warning'] = f'DeepSeek API fallback triggered: {e}'
        else:
            result = self._fallback_parse(' '.join(m['content'] for m in self.history if m['role'] == 'user'))
            result['api_warning'] = 'DEEPSEEK_API_KEY not set; using local Chinese semantic fallback.'

        result = self._validate_and_normalize(result)
        result['planner_source'] = used_source
        result['model'] = self.model
        result['thinking_level'] = self.thinking_level
        if self.last_usage:
            result['usage'] = self.last_usage
            result['reasoning_len'] = self.last_reasoning_len

        assistant_summary = result.get('clarification_question') or result.get('reply_speech') or '收到指令'
        self.history.append({'role': 'assistant', 'content': assistant_summary})

        if result.get('status') == 'ready':
            # Clear multi-turn clarification state once executable plan is locked
            self.history.clear()
        return result

    def _call_deepseek_api(self) -> Dict[str, Any]:
        messages = [{'role': 'system', 'content': SYSTEM_PROMPT}] + self.history
        payload: Dict[str, Any] = {
            'model': self.model,
            'messages': messages,
            'response_format': {'type': 'json_object'},
        }
        if self.thinking_level == 'off':
            payload['thinking'] = {'type': 'disabled'}
            payload['reasoning_effort'] = 'none'
            payload['temperature'] = 0.1
        else:
            payload['thinking'] = {'type': 'enabled'}
            payload['reasoning_effort'] = 'low'

        body = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(
            self.base_url,
            data=body,
            headers={
                'Content-Type': 'application/json',
                'Authorization': f'Bearer {self.api_key}',
            },
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw = json.loads(resp.read().decode('utf-8'))
        msg = raw['choices'][0]['message']
        self.last_usage = raw.get('usage', {})
        self.last_reasoning_len = len(msg.get('reasoning_content') or '')
        content = msg.get('content', '') or ''
        # Strip accidental markdown fences if any
        content = re.sub(r'^```(?:json)?\s*|\s*```$', '', content.strip())
        return json.loads(content)

    def _fallback_parse(self, text: str) -> Dict[str, Any]:
        """Offline Chinese parser supporting direct names + fuzzy attributes for reliable local testing."""
        t = text.strip()
        if any(k in t for k in ('在哪', '在哪里', '去哪', '记忆', '常在', '位置')):
            person = self._match_person(t)
            return {
                'intent': 'query_memory',
                'status': 'ready',
                'fruit': None,
                'target_person': person,
                'hint_region': None,
                'clarification_question': None,
                'reply_speech': '好的，我来为您查询语义记忆地图。',
                'plan': [],
            }

        if any(k in t for k in ('回厨房', '返回厨房', '回去待命')) and not any(k in t for k in ('拿', '送', '递', '给')):
            return {
                'intent': 'return_kitchen',
                'status': 'ready',
                'fruit': None,
                'target_person': None,
                'hint_region': 'kitchen',
                'clarification_question': None,
                'reply_speech': '收到，正在返回厨房待命。',
                'plan': [{'step': 1, 'action': 'navigate', 'target': 'kitchen_home'}],
            }

        fruit = self._match_fruit(t)
        person = self._match_person(t)
        region = self._match_region(t)

        if fruit is None and person is None:
            return {
                'intent': 'unknown',
                'status': 'need_clarification',
                'fruit': None,
                'target_person': None,
                'hint_region': region,
                'clarification_question': '请问您想把餐桌上的哪种水果（苹果/橘子/香蕉/梨/葡萄）拿给哪位人物（人物A~E）？',
                'reply_speech': '请告诉我需要递送的水果和目标人物。',
                'plan': [],
            }
        if fruit is None:
            return {
                'intent': 'deliver_fruit',
                'status': 'need_clarification',
                'fruit': None,
                'target_person': person,
                'hint_region': region,
                'clarification_question': f'请问您想给{person}拿哪种水果呢？（餐桌上有苹果、橘子、香蕉、梨和葡萄）',
                'reply_speech': f'请问您想给{person}拿哪种水果？',
                'plan': [],
            }
        if person is None:
            return {
                'intent': 'deliver_fruit',
                'status': 'need_clarification',
                'fruit': fruit,
                'target_person': None,
                'hint_region': region,
                'clarification_question': f'请问要把{fruit}拿给哪位人物呢？（人物A、B、C、D 或 E）',
                'reply_speech': f'请问要把{fruit}拿给哪位人物？',
                'plan': [],
            }

        return {
            'intent': 'deliver_fruit',
            'status': 'ready',
            'fruit': fruit,
            'target_person': person,
            'hint_region': region,
            'clarification_question': None,
            'reply_speech': f'收到指令！我先去餐桌抓取{fruit}，再寻找并递送给{person}，完成后返回厨房。',
            'plan': self._build_delivery_plan(fruit, person, region),
        }

    @staticmethod
    def _match_fruit(t: str) -> Optional[str]:
        rules = [
            ('apple', ['苹果', '红水果', '红色水果', '红色的水果', '红色圆', 'apple']),
            ('orange', ['橘子', '橙子', '柑橘', '橙色', 'orange']),
            ('banana', ['香蕉', '黄色长', '长条', '弯的', '黄水果', '黄色水果', 'banana']),
            ('pear', ['梨', '鸭梨', '香梨', '绿色水果', '绿色的水果', '黄绿', 'pear']),
            ('grape', ['葡萄', '紫水果', '紫色水果', '紫色成串', '一串', '成串', 'grape']),
        ]
        for key, kws in rules:
            if any(k in t.lower() for k in kws):
                return key
        return None

    @staticmethod
    def _match_person(t: str) -> Optional[str]:
        tl = t.lower()
        rules = [
            ('person_A', ['人物a', 'person_a', 'person a', '蓝衣', '蓝色上衣', '蓝衣服', '蓝色t恤', '蓝t恤', '高个男']),
            ('person_B', ['人物b', 'person_b', 'person b', '红衣', '红色上衣', '红衣服', '红裙', '红连衣裙', '手提包', '拎包']),
            ('person_C', ['人物c', 'person_c', 'person c', '黄衣', '黄色卫衣', '黄色t恤', '黄t恤', '黄色上衣', '马尾', '矮个']),
            ('person_D', ['人物d', 'person_d', 'person d', '绿衣', '绿上衣', '绿色上衣', '绿衣服', '绿t恤', '绿色t恤', '手机', '偏壮']),
            ('person_E', ['人物e', 'person_e', 'person e', '紫衣', '紫色外套', '紫衣服', '紫裙', '紫色连衣裙', '平板', '记事本', '写字板']),
        ]
        for key, kws in rules:
            if any(k in tl for k in kws):
                return key
        return None

    @staticmethod
    def _match_region(t: str) -> Optional[str]:
        rules = [
            ('living_room', ['客厅']),
            ('dining_room', ['餐厅']),
            ('bedroom', ['卧室', '房间']),
            ('kitchen', ['厨房']),
            ('balcony', ['阳台']),
        ]
        for key, kws in rules:
            if any(k in t for k in kws):
                return key
        return None

    @staticmethod
    def _build_delivery_plan(fruit: str, person: str, hint_region: Optional[str]) -> List[Dict[str, Any]]:
        return [
            {'step': 1, 'action': 'navigate', 'target': 'dining_table_dock'},
            {'step': 2, 'action': 'detect_and_grasp', 'fruit': fruit},
            {'step': 3, 'action': 'search_person', 'person': person, 'hint_region': hint_region},
            {'step': 4, 'action': 'follow_and_place', 'person': person, 'max_distance_m': 0.5},
            {'step': 5, 'action': 'navigate', 'target': 'kitchen_home'},
        ]

    def _validate_and_normalize(self, res: Dict[str, Any]) -> Dict[str, Any]:
        """Guarantees strict executable schema even if LLM slightly deviates."""
        intent = res.get('intent', 'unknown')
        fruit = res.get('fruit') if res.get('fruit') in VALID_FRUITS else None
        person = res.get('target_person') if res.get('target_person') in VALID_PERSONS else None
        hint = res.get('hint_region') if res.get('hint_region') in VALID_REGIONS else None
        res['fruit'] = fruit
        res['target_person'] = person
        res['hint_region'] = hint

        if intent == 'deliver_fruit':
            if fruit and person:
                res['status'] = 'ready'
                res['clarification_question'] = None
                if not res.get('plan') or len(res['plan']) < 4:
                    res['plan'] = self._build_delivery_plan(fruit, person, hint)
            else:
                res['status'] = 'need_clarification'
                res['plan'] = []
                if not res.get('clarification_question'):
                    res['clarification_question'] = '请补充具体要递送的水果和目标人物（人物A~E）。'
        return res
