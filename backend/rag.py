import json
import os
from typing import List, Dict, Any
import numpy as np

try:
    import faiss
except ImportError:
    faiss = None

class CaseRetriever:
    """涉老反诈案例检索器：优先使用向量检索 (FAISS + text-embedding-v3)，无 Key 时退化为字符 n-gram 相似度便于离线演示。"""

    def __init__(self, cases_path: str = "data/cases_sample.json", embed_client=None):
        with open(cases_path, "r", encoding="utf-8") as f:
            self.cases: List[Dict[str, Any]] = json.load(f)
        self.embed_client = embed_client
        self.index = None
        self._build_index()

    def _case_doc(self, c: Dict[str, Any]) -> str:
        signals = " ".join(c.get("key_signals", []))
        return f"{c['fraud_type']} {c['summary']} {signals}"

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        if self.embed_client is not None:
            resp = self.embed_client.embeddings.create(
                model="text-embedding-v3",
                input=texts,
            )
            vecs = np.array([d.embedding for d in resp.data], dtype="float32")
        else:
            # 轻量哈希词袋退化，保障无网或演示环境下接口可用
            dim = 256
            vecs = np.zeros((len(texts), dim), dtype="float32")
            for i, t in enumerate(texts):
                for ch in t:
                    vecs[i, hash(ch) % dim] += 1.0
                for j in range(len(t) - 1):
                    vecs[i, hash(t[j:j+2]) % dim] += 1.5
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
        return vecs / norms

    def _build_index(self):
        docs = [self._case_doc(c) for c in self.cases]
        vecs = self._embed_texts(docs)
        self._vecs = vecs
        if faiss is not None:
            self.index = faiss.IndexFlatIP(vecs.shape[1])
            self.index.add(vecs)

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        q_vec = self._embed_texts([query])
        k = min(top_k, len(self.cases))
        if self.index is not None:
            scores, idxs = self.index.search(q_vec, k)
            pairs = zip(idxs[0], scores[0])
        else:
            sims = (self._vecs @ q_vec.T).reshape(-1)
            order = np.argsort(-sims)[:k]
            pairs = [(int(i), float(sims[i])) for i in order]

        results = []
        for idx, sc in pairs:
            item = dict(self.cases[int(idx)])
            item["similarity"] = round(float(sc), 3)
            results.append(item)
        return results
