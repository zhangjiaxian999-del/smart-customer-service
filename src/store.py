"""向量库封装（ChromaDB 持久化）。

包含两个集合：
1. kb_chunks            —— 知识片段文本 + 归一化向量
2. embedding_metadata   —— 每个向量的元数据（来源、维度、范数、摘要等）
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import chromadb
import numpy as np
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.config import Settings

from .config import EMBED_DIM, KB_COLLECTION, META_COLLECTION, VECTOR_DIR


class ExternalEmbeddingFunction(EmbeddingFunction[Documents]):
    """占位 embedding 函数。

    所有向量均由本项目自行计算并随 add/query 显式传入，
    Chroma 只需一个可序列化的函数对象，避免加载内置 ONNX 模型。
    """

    def __init__(self) -> None:
        pass

    def __call__(self, input: Documents) -> Embeddings:
        return [[0.0] for _ in input]

    @staticmethod
    def name() -> str:
        return "external-embedding"

    def get_config(self) -> dict:
        return {}

    @classmethod
    def build_from_config(cls, config: dict) -> "ExternalEmbeddingFunction":
        return cls()

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> list[str]:
        return ["cosine", "l2", "ip"]


def _new_client(persist_dir: Path):
    return chromadb.PersistentClient(
        path=str(persist_dir),
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )


class VectorStore:
    def __init__(self, persist_dir: Path = VECTOR_DIR):
        persist_dir = Path(persist_dir)
        persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = _new_client(persist_dir)
        self.kb = self._collection(KB_COLLECTION, "客服知识库分块向量")
        self.meta = self._collection(META_COLLECTION, "向量元数据（embedding_metadata）")

    def _collection(self, name: str, description: str):
        """获取集合；若历史数据使用了其他 embedding 函数则重建该集合。"""
        try:
            return self.client.get_or_create_collection(
                name=name,
                metadata={"description": description},
                embedding_function=ExternalEmbeddingFunction(),
            )
        except ValueError:
            self.client.delete_collection(name)
            return self.client.get_or_create_collection(
                name=name,
                metadata={"description": description},
                embedding_function=ExternalEmbeddingFunction(),
            )

    # ------------------------------------------------------------------ 写入
    def reset(self) -> None:
        for name in (KB_COLLECTION, META_COLLECTION):
            try:
                self.client.delete_collection(name)
            except Exception:  # 集合不存在时忽略
                pass
        self.kb = self._collection(KB_COLLECTION, "客服知识库分块向量")
        self.meta = self._collection(META_COLLECTION, "向量元数据（embedding_metadata）")

    def add_chunks(self, chunks, vectors: np.ndarray, model_name: str) -> None:
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ids, docs, metas, embeds = [], [], [], []
        meta_ids, meta_docs, meta_metas, meta_embeds = [], [], [], []

        for chunk, vec in zip(chunks, vectors):
            vec = np.asarray(vec, dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            digest = hashlib.sha1(np.round(vec, 6).tobytes()).hexdigest()[:12]
            preview = ", ".join(f"{v:.4f}" for v in vec[:8])

            ids.append(chunk.chunk_id)
            docs.append(chunk.text)
            embeds.append(vec.tolist())
            metas.append(
                {
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "section": chunk.section,
                    "source": chunk.source,
                    "chunk_index": int(chunk.chunk_index),
                    "char_count": len(chunk.text),
                }
            )

            meta_ids.append(chunk.chunk_id)
            meta_docs.append(preview)
            # 占位向量：避免 Chroma 调用内置 embedding 模型，元数据集合不参与检索
            meta_embeds.append([0.0])
            meta_metas.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "section": chunk.section,
                    "source": chunk.source,
                    "chunk_index": int(chunk.chunk_index),
                    "char_count": len(chunk.text),
                    "dim": int(vec.shape[0]),
                    "norm": round(norm, 6),
                    "model": model_name,
                    "digest": digest,
                    "vector_preview": preview,
                    "created_at": created_at,
                }
            )

        self.kb.add(ids=ids, documents=docs, metadatas=metas, embeddings=embeds)
        # 元数据集合显式传入占位向量，不触发内置 embedding 模型
        self.meta.add(
            ids=meta_ids,
            documents=meta_docs,
            metadatas=meta_metas,
            embeddings=meta_embeds,
        )

    # ------------------------------------------------------------------ 查询
    def count(self) -> int:
        return int(self.kb.count())

    def query(self, vector: np.ndarray, top_k: int) -> list[dict]:
        total = self.count()
        if total == 0:
            return []
        result = self.kb.query(
            query_embeddings=[np.asarray(vector, dtype=np.float32).tolist()],
            n_results=max(1, min(top_k, total)),
            include=["documents", "metadatas", "distances"],
        )
        hits: list[dict] = []
        for doc_id, doc, meta, dist in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            # 向量均已归一化，L2 距离与余弦相似度可直接换算
            hits.append(
                {
                    "chunk_id": doc_id,
                    "doc_id": meta["doc_id"],
                    "title": meta["title"],
                    "section": meta["section"],
                    "source": meta["source"],
                    "text": doc,
                    "score": round(1.0 - float(dist) / 2.0, 4),
                }
            )
        return hits

    # ------------------------------------------------------------------ 读取
    def meta_records(self, limit: int | None = None) -> list[dict]:
        data = self.meta.get(include=["metadatas"])
        records = sorted(
            data["metadatas"] or [],
            key=lambda m: (m.get("doc_id", ""), m.get("chunk_index", 0)),
        )
        if limit:
            records = records[:limit]
        return records

    def collection_info(self) -> dict:
        records = self.meta_records(limit=1)
        return {
            "kb_collection": KB_COLLECTION,
            "meta_collection": META_COLLECTION,
            "chunk_count": self.count(),
            "meta_count": int(self.meta.count()),
            "dim": int(records[0]["dim"]) if records else EMBED_DIM,
            "metric": "cosine（归一化向量 L2 距离换算）",
        }

    def export_meta_json(self) -> str:
        return json.dumps(self.meta_records(), ensure_ascii=False, indent=2)
