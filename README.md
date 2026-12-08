# 识诈·守护 (shizha-shouhu)

《专创融合》课程小组项目原型代码：面向老年人的可解释多模态 AI 反诈助手。

人工智能学院 人工智能2502（任课教师：张基）｜小组成员：王傅锐（组长）、徐剑、马健菠、张宏瑞、朱旨聪、夏润东

## 项目简介

针对老年人看不懂复杂反诈术语、不擅长打字描述、出事后家人难以及时知情等问题，做了一个轻量手机 H5 原型。支持粘贴文本、上传聊天/短信截图、语音转写三种输入方式，通过「规则引擎 + RAG 案例库 + 大模型结构化研判 + 五重校验护栏」输出红/黄/绿风险卡片、大白话说明、相似公安真实案例和慢速语音播报；判定为高风险时向绑定的子女端推送脱敏提醒。

## 目录结构

```text
shizha-shouhu/
├── backend/
│   ├── main.py          # FastAPI 接口入口
│   ├── privacy.py       # 手机号/身份证/银行卡/姓名脱敏（原始截图仅内存处理）
│   ├── rules.py         # 通道 A：68 项高危动作词库 + 谐音归一 + 域名规则
│   ├── rag.py           # 通道 B-1：FAISS 向量检索与案例库管理
│   ├── llm_judge.py     # 通道 B-2：Qwen-Plus 结构化研判与安全校验护栏
│   └── multimodal.py    # Qwen-VL 截图解析、Paraformer ASR 与 edge-tts 语音播报
├── frontend/
│   └── index.html       # 适老化大字 H5 原型与子女端联动预览
├── data/
│   ├── cases_sample.json # 公开涉老反诈案例脱敏样例（完整库 128 条）
│   └── README.md         # 数据来源与隐私脱敏说明
├── docs/
│   └── annotation_guide_v1.md  # 涉老反诈评测集标注规范 v1.0
└── eval/
    ├── run_eval.py          # 基线对比（E1）与消融实验（E2）评测脚本
    └── prompt_changelog.md  # Prompt v1 -> v2 迭代与错例复盘记录
```

## 快速启动

```bash
pip install -r requirements.txt
export DASHSCOPE_API_KEY="你的阿里云百炼Key"
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

启动后在手机或浏览器访问 `http://localhost:8000/` 即可打开适老化 H5 页面；未配置 API Key 时，前端支持切换本地演示模式预览完整交互与卡片效果。

## 已有开源资源与数据致谢

- 大模型与多模态接口：阿里云百炼 `qwen-plus`、`qwen-vl-plus`、`text-embedding-v3`、`paraformer-v2`（对比评测使用 `DeepSeek-R1`）
- 公开语料与案情参考：
  - CCL23-Eval 任务 6：电信网络诈骗案件分类公开案情语料（CCL 2023）
  - TeleAntiFraud-28k：语音-文本慢思考电信诈骗数据集（arXiv:2503.24115）
  - 公安部刑侦局及各地反诈中心公开通报涉老典型案例
- 语音合成：`edge-tts`；本地向量索引：`FAISS`

> 说明：本仓库仅用于课程研究与原型验证，研判结果仅供防诈参考。实际遇转账或账户异常情况请直接拨打 96110 或联系公安机关。
