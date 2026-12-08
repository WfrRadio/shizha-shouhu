import time
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from backend.privacy import mask_sensitive_text
from backend.rules import evaluate_rules
from backend.rag import CaseRetriever
from backend.llm_judge import AntiFraudJudge
from backend.multimodal import extract_text_from_image_bytes, synthesize_elder_speech

app = FastAPI(title="识诈·守护 反诈研判原型 API", version="2.0.0")

retriever = CaseRetriever(cases_path="data/cases_sample.json")
judge_engine = AntiFraudJudge(model="qwen-plus")
FRONTEND_HTML = Path("frontend/index.html")

class TextRequest(BaseModel):
    text: str
    guardian_name: Optional[str] = "女儿（小陈）"

def _run_pipeline(raw_text: str, guardian_name: str):
    t0 = time.perf_counter()
    masked_text, mask_stats = mask_sensitive_text(raw_text)
    rule_res = evaluate_rules(masked_text)
    cases = retriever.retrieve(rule_res.normalized_text, top_k=3)
    verdict = judge_engine.judge(rule_res.normalized_text, rule_res, cases)
    latency_ms = int((time.perf_counter() - t0) * 1000)

    cited_map = {c["case_id"]: c for c in cases}
    cited_details = [cited_map[cid] for cid in verdict.cited_case_ids if cid in cited_map]

    family_alert = None
    if verdict.risk_level == "high":
        family_alert = {
            "notified": True,
            "guardian": guardian_name,
            "summary": f"检测到长辈收到疑似【{verdict.fraud_type}】高风险信息，系统已语音劝阻并提示拨打96110。",
            "advice_for_child": "建议先温和安抚老人，不要指责，通过电话或当面帮忙核实后再做决定。",
        }

    return {
        "verdict": verdict.model_dump(),
        "cited_cases": cited_details,
        "rule_hits": rule_res.matched_actions,
        "mask_stats": mask_stats,
        "family_alert": family_alert,
        "latency_ms": latency_ms,
    }

@app.get("/", response_class=HTMLResponse)
def index():
    if FRONTEND_HTML.exists():
        return FRONTEND_HTML.read_text(encoding="utf-8")
    return "<h3>识诈·守护 API 运行中</h3>"

@app.post("/api/analyze/text")
def analyze_text(req: TextRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="输入内容不能为空")
    return _run_pipeline(req.text, req.guardian_name or "家人")

@app.post("/api/analyze/image")
async def analyze_image(file: UploadFile = File(...), guardian_name: str = "女儿（小陈）"):
    img_bytes = await file.read()
    try:
        extracted = extract_text_from_image_bytes(img_bytes, mime=file.content_type or "image/png")
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    result = _run_pipeline(extracted, guardian_name)
    result["extracted_preview"], _ = mask_sensitive_text(extracted)
    return result

@app.post("/api/tts")
async def tts_endpoint(req: TextRequest):
    audio = await synthesize_elder_speech(req.text[:300])
    return Response(content=audio, media_type="audio/mpeg")
