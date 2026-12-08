import json
import os
from typing import List, Literal, Optional
from pydantic import BaseModel, Field, ValidationError
from openai import OpenAI

from backend.rules import RuleResult

DISCLAIMER = "本结果仅供防诈参考，涉及转账、验证码或屏幕共享请先挂断，并拨打 96110 或联系家人核实。"

class JudgeOutput(BaseModel):
    risk_level: Literal["high", "medium", "low"]
    fraud_type: str = Field(..., max_length=32)
    reasons: List[str] = Field(..., min_length=1, max_length=4)
    cited_case_ids: List[str] = Field(default_factory=list)
    plain_message: str = Field(..., max_length=180)
    next_actions: List[str] = Field(..., min_length=1, max_length=3)
    guardrail_notes: List[str] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER

SYSTEM_PROMPT_V2 = """你是面向 60 岁以上老年人的反诈辅助研判助手“识诈·守护”。
请严格遵守以下要求：
1. 仔细区分“真实诈骗诱导”与“正常银行/快递/社区通知或无反常限制的亲友聊天”。
2. 用老人一眼看得懂的大白话说明理由，禁用“社会工程学、URL、APK、钓鱼载体”等专业术语。
3. 只能引用下方提供的真实案例编号（cited_case_ids），绝对禁止编造不存在的编号；若判为低风险，cited_case_ids 留空数组 []。
4. 仅输出符合 JSON Schema 的纯 JSON 对象，不要包含 Markdown 代码块或额外文字。
JSON 字段：
- risk_level: "high" | "medium" | "low"
- fraud_type: 简短类型名（低风险填"暂未见明显诈骗特征"）
- reasons: 2-3条大白话拆解，每条不超过35字，必须对应输入事实
- cited_case_ids: 从候选案例中选择最相关的 0-2 个 case_id
- plain_message: 写给老人听的一段温暖、直接的口语提醒（60-120字）
- next_actions: 1-3条具体可执行动作
"""

class AntiFraudJudge:
    def __init__(self, model: str = "qwen-plus"):
        api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
        self.model = model
        self.client: Optional[OpenAI] = None
        if api_key:
            self.client = OpenAI(
                api_key=api_key,
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            )

    def _build_user_prompt(self, text: str, rule_res: RuleResult, cases: list) -> str:
        cases_str = "\n".join(
            f"[{c['case_id']}] ({c['fraud_type']}): {c['summary']}" for c in cases
        )
        return (
            f"【用户输入（已脱敏）】\n{text}\n\n"
            f"【通道A规则扫描特征】\n"
            f"规则初分={rule_res.rule_score}, 高危动作命中={rule_res.matched_actions}, "
            f"紧迫词={rule_res.matched_urgency}, 可疑网址={rule_res.suspicious_urls}\n\n"
            f"【候选公安真实案例（仅允许引用下列编号）】\n{cases_str}"
        )

    def _apply_guardrails(self, parsed: JudgeOutput, rule_res: RuleResult, valid_ids: set) -> JudgeOutput:
        notes = list(parsed.guardrail_notes)
        # 护栏1：过滤或阻断非法引用 ID
        bad_ids = [cid for cid in parsed.cited_case_ids if cid not in valid_ids]
        if bad_ids:
            raise ValueError(f"发现未授权案例引用: {bad_ids}")

        # 护栏2：双通道“宁严勿松”降级机制
        if rule_res.high_risk_action and parsed.risk_level == "low":
            parsed.risk_level = "medium"
            parsed.fraud_type = "含高危操作特征，需谨慎核实"
            parsed.reasons.insert(
                0,
                f"检测到高危关键词（{'、'.join(rule_res.matched_actions[:2] or ['陌生网址'])}），按宁严勿松原则升级提醒。"
            )
            if "先给子女或家人打个电话确认" not in parsed.next_actions:
                parsed.next_actions.insert(0, "先给子女或家人打个电话确认，不要急着操作")
            notes.append("dual_channel_upgrade: low->medium")

        parsed.guardrail_notes = notes
        parsed.disclaimer = DISCLAIMER
        return parsed

    def _fallback_rule_judge(self, text: str, rule_res: RuleResult, cases: list) -> JudgeOutput:
        """无 API Key 或连续重试失败时的保守规则兜底输出。"""
        top = cases[0] if cases else None
        if rule_res.rule_score >= 0.65:
            return JudgeOutput(
                risk_level="high",
                fraud_type=top["fraud_type"] if top else "疑似高危电信诈骗",
                reasons=[
                    f"消息里出现了高危要求：{'、'.join(rule_res.matched_actions[:3] or ['可疑链接'])}。",
                    "正规银行、医保局或微信客服绝不会让您点陌生网址、开屏幕共享或转进安全账户。",
                ],
                cited_case_ids=[top["case_id"]] if top else [],
                plain_message="大爷大妈千万别着急操作！这条消息很像骗子套路，先停下手头转账和点链接，马上给子女或 96110 打个电话核实。",
                next_actions=["立刻停止操作、不要转钱", "挂断电话并拨打 96110", "联系家人一起核实"],
                guardrail_notes=["fallback_mode"],
            )
        if rule_res.rule_score >= 0.25 or rule_res.high_risk_action:
            return JudgeOutput(
                risk_level="medium",
                fraud_type="存在可疑特征，需谨慎核实",
                reasons=[
                    "内容带有促销引流、紧迫催促或陌生链接等需要注意的字眼。",
                    "拿不准真假时先不要现场交钱或填写个人银行卡信息。",
                ],
                cited_case_ids=[top["case_id"]] if top else [],
                plain_message="这条消息暂时不能确定完全安全，常见于先送小礼品或催着办事的套路，建议先问问子女再决定。",
                next_actions=["先给家人打个电话商量", "不要填写银行卡密码和验证码"],
                guardrail_notes=["fallback_mode"],
            )
        return JudgeOutput(
            risk_level="low",
            fraud_type="暂未见明显诈骗特征",
            reasons=["未检测到要求转账、报验证码、屏幕共享或陌生高危网址。"],
            cited_case_ids=[],
            plain_message="目前看这条消息属于常规提醒，没有让您转钱或点陌生网站，可以安心；如果对方后面突然要验证码请再查一次。",
            next_actions=["正常查看即可，仍需妥善保管短信验证码"],
            guardrail_notes=["fallback_mode"],
        )

    def judge(self, text: str, rule_res: RuleResult, cases: list) -> JudgeOutput:
        if self.client is None:
            return self._fallback_rule_judge(text, rule_res, cases)

        valid_ids = {c["case_id"] for c in cases}
        user_msg = self._build_user_prompt(text, rule_res, cases)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_V2},
            {"role": "user", "content": user_msg},
        ]

        # 护栏3：JSON Schema 与引用核验，失败最多重试 2 次
        for attempt in range(3):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.1,
                    response_format={"type": "json_object"},
                )
                raw = resp.choices[0].message.content or "{}"
                parsed = JudgeOutput.model_validate_json(raw)
                return self._apply_guardrails(parsed, rule_res, valid_ids)
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                messages.append({"role": "user", "content": f"上次输出校验失败({exc})，请严格修正后仅输出合法 JSON。"})
            except Exception:
                break

        return self._fallback_rule_judge(text, rule_res, cases)
