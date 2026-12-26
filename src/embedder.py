"""向量化模型。

采用「字符 n-gram TF-IDF + TruncatedSVD 降维」构建稠密语义向量：
无需下载大模型权重、可离线运行，中文短文本检索效果稳定，
向量维度固定（默认 256），便于写入向量库并展示 embedding_metadata。
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .config import EMBED_DIM


class Embedder:
    def __init__(self, vectorizer: TfidfVectorizer, svd: TruncatedSVD):
        self.vectorizer = vectorizer
        self.svd = svd

    @property
    def dim(self) -> int:
        return int(self.svd.n_components)

    @property
    def name(self) -> str:
        return f"tfidf-charwb(1,3)+svd-{self.dim}d"

    @classmethod
    def fit(cls, corpus: list[str], dim: int = EMBED_DIM) -> "Embedder":
        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(1, 3),
            min_df=1,
            sublinear_tf=True,
            max_features=20000,
        )
        matrix = vectorizer.fit_transform(corpus)
        n_components = max(2, min(dim, matrix.shape[0] - 1, matrix.shape[1] - 1))
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        svd.fit(matrix)
        return cls(vectorizer, svd)

    def encode(self, texts: list[str]) -> np.ndarray:
        matrix = self.vectorizer.transform(texts)
        dense = self.svd.transform(matrix)
        dense = normalize(dense, norm="l2")
        return dense.astype(np.float32)

    # ---------------------------------------------------------------- 持久化
    def save(self, path) -> None:
        import joblib

        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vectorizer": self.vectorizer, "svd": self.svd}, path)

    @classmethod
    def load(cls, path) -> "Embedder":
        import joblib

        payload = joblib.load(path)
        return cls(payload["vectorizer"], payload["svd"])

    # ---------------------------------------------------------------- 元数据
    def describe(self) -> dict:
        return {
            "model": self.name,
            "dim": self.dim,
            "analyzer": "char_wb ngram(1,3)",
            "reduction": "TruncatedSVD",
            "normalized": True,
            "vocabulary": len(self.vectorizer.get_feature_names_out()),
        }
