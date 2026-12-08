import re
from typing import Tuple, Dict

PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d)(\d{4})(\d{4})(?!\d)")
IDCARD_RE = re.compile(r"(?<!\d)(\d{6})(19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d{3}[0-9Xx](?!\d)")
BANK_RE = re.compile(r"(?<!\d)(\d{4})\d{8,11}(\d{4})(?!\d)")
TAIL_RE = re.compile(r"(尾号\s*)(\d{4})")

def mask_sensitive_text(text: str) -> Tuple[str, Dict[str, int]]:
    """对输入文本做基础隐私脱敏，落盘日志前必须调用。"""
    stats = {"phone": 0, "idcard": 0, "bank": 0}

    def _mask_phone(m):
        stats["phone"] += 1
        return f"{m.group(1)}****{m.group(3)}"

    def _mask_id(m):
        stats["idcard"] += 1
        return f"{m.group(1)}********[身份证已脱敏]"

    def _mask_bank(m):
        stats["bank"] += 1
        return f"{m.group(1)}********{m.group(2)}"

    out = IDCARD_RE.sub(_mask_id, text)
    out = BANK_RE.sub(_mask_bank, out)
    out = PHONE_RE.sub(_mask_phone, out)
    out = TAIL_RE.sub(r"\1****", out)
    return out, stats
