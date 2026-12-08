import base64
import os
import tempfile
from openai import OpenAI

VL_PROMPT = (
    "请提取这张手机聊天或短信截图中的核心信息，忽略顶部电量、时间、信号栏和无关群名。"
    "重点按顺序输出：1) 发件人/对方昵称；2) 最近 3 条关键对话气泡原文（尤其是涉及金额、扣费、转账、验证码、会议软件或链接的内容）；"
    "3) 截图里出现的所有网址或二维码文字提示。直接输出纯文本。"
)

def extract_text_from_image_bytes(img_bytes: bytes, mime: str = "image/png") -> str:
    """调用 Qwen-VL-Plus 解析截图；图片仅以 Base64 在内存流转，不写入磁盘。"""
    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("未配置 DASHSCOPE_API_KEY，无法在线调用 Qwen-VL-Plus")

    b64 = base64.b64encode(img_bytes).decode("utf-8")
    client = OpenAI(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    resp = client.chat.completions.create(
        model="qwen-vl-plus",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VL_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            }
        ],
    )
    return (resp.choices[0].message.content or "").strip()

async def synthesize_elder_speech(text: str) -> bytes:
    """使用 edge-tts 合成 0.85 倍慢速、吐字清晰的中文女声播报音频。"""
    import edge_tts

    communicate = edge_tts.Communicate(text=text, voice="zh-CN-XiaoxiaoNeural", rate="-15%")
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as tmp:
        await communicate.save(tmp.name)
        tmp.seek(0)
        return tmp.read()
