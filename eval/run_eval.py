"""对比实验 (E1) 与消融实验 (E2) 统一评测脚本。
用法:
  python -m eval.run_eval --dataset data/testset_v1.0.json --mode full
  python -m eval.run_eval --dataset data/testset_v1.0.json --mode no_rule
"""
import argparse
import json
from pathlib import Path
from backend.rules import evaluate_rules
from backend.rag import CaseRetriever
from backend.llm_judge import AntiFraudJudge

def compute_metrics(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    n = len(y_true) or 1
    acc = (tp + tn) / n
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "N": n, "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "accuracy": round(acc * 100, 1),
        "precision": round(prec * 100, 1),
        "recall": round(rec * 100, 1),
        "f1": round(f1 * 100, 1),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="JSONL/JSON 评测集路径")
    parser.add_argument("--mode", choices=["rule_only", "full", "no_rag", "no_rule"], default="full")
    args = parser.parse_args()

    path = Path(args.dataset)
    if not path.exists():
        raise FileNotFoundError(f"未找到评测集 {path}，请参考 data/README.md 准备本地脱敏数据。")

    items = json.loads(path.read_text(encoding="utf-8"))
    retriever = CaseRetriever("data/cases_sample.json")
    judge = AntiFraudJudge()

    y_true, y_pred = [], []
    for row in items:
        label = 1 if row["label"] in ("high", "medium", 1) else 0
        y_true.append(label)
        rule_res = evaluate_rules(row["text"])
        if args.mode == "rule_only":
            pred = 1 if (rule_res.high_risk_action or rule_res.rule_score >= 0.35) else 0
        else:
            cases = [] if args.mode == "no_rag" else retriever.retrieve(rule_res.normalized_text, top_k=3)
            if args.mode == "no_rule":
                rule_res.high_risk_action = False
                rule_res.matched_actions = []
            out = judge.judge(rule_res.normalized_text, rule_res, cases)
            pred = 1 if out.risk_level in ("high", "medium") else 0
        y_pred.append(pred)

    print(json.dumps({"mode": args.mode, **compute_metrics(y_true, y_pred)}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
