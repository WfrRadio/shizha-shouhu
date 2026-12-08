import re
from dataclasses import dataclass, field
from typing import List

# 常见涉诈谐音/拆分词映射表（v2 针对错别字漏报补充）
HOMOPHONE_MAP = {
    "转米": "转账",
    "打米": "打钱",
    "安荃": "安全",
    "账护": "账户",
    "V信": "微信",
    "v信": "微信",
    "微⭐": "微信",
    "验正码": "验证码",
    "屏幕共想": "屏幕共享",
    "百万保帐": "百万保障",
}

# 高危资金/远程控制动作词（命中任一项即标记 high_risk_action=True）
HIGH_RISK_ACTIONS = [
    "安全账户", "安全核验账户", "清查账户", "验资", "屏幕共享", "共享屏幕",
    "远程控制", "银联会议", "云会议", "下载会议", "短信验证码", "报验证码",
    "百万保障", "到期自动扣费", "每月扣费", "关闭免密", "电子通缉令",
    "涉案冻结", "医保卡停用", "刷流水", "激活费", "保证金", "保释金",
    "转到朋友卡", "别告诉家人", "背着家人", "不能告诉任何人",
]

# 紧迫/诱导特征词
URGENCY_TERMS = [
    "今天12点", "马上扣款", "立即处理", "限时", "过期作废", "保本高息",
    "内部名额", "免费领鸡蛋", "专家义诊", "现场补贴", "以房养老", "高价回收",
]

SUSPICIOUS_URL_RE = re.compile(
    r"https?://[\w\-\.]+\.(top|xyz|vip|cc|icu|buzz|shop|click|club)(?:/[^\s]*)?",
    re.IGNORECASE,
)
IP_URL_RE = re.compile(r"https?://\d{1,3}(?:\.\d{1,3}){3}[:/\w\-\.]*")

@dataclass
class RuleResult:
    normalized_text: str
    rule_score: float
    high_risk_action: bool
    matched_actions: List[str] = field(default_factory=list)
    matched_urgency: List[str] = field(default_factory=list)
    suspicious_urls: List[str] = field(default_factory=list)

def normalize_text(text: str) -> str:
    res = text.strip()
    for k, v in HOMOPHONE_MAP.items():
        res = res.replace(k, v)
    return res

def evaluate_rules(text: str) -> RuleResult:
    norm = normalize_text(text)
    actions = [w for w in HIGH_RISK_ACTIONS if w in norm]
    urgency = [w for w in URGENCY_TERMS if w in norm]
    urls = [m.group(0) for m in SUSPICIOUS_URL_RE.finditer(norm)]
    urls += [m.group(0) for m in IP_URL_RE.finditer(norm)]

    score = 0.0
    score += min(len(actions) * 0.35, 0.75)
    score += min(len(urgency) * 0.12, 0.25)
    if urls:
        score += 0.30
    score = round(min(score, 1.0), 3)

    return RuleResult(
        normalized_text=norm,
        rule_score=score,
        high_risk_action=bool(actions or urls),
        matched_actions=actions,
        matched_urgency=urgency,
        suspicious_urls=urls,
    )
