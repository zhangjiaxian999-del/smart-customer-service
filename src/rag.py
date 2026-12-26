"""RAG 引擎：索引构建 → 向量检索 → 答案组织。"""

from __future__ import annotations

import re
import time
from pathlib import Path

from .config import (
    DEFAULT_THRESHOLD,
    DEFAULT_TOP_K,
    EMBEDDER_FILE,
    HISTORY_DIR,
    HOTLINE,
    KNOWLEDGE_DIR,
    VECTOR_DIR,
)
from .embedder import Embedder
from .history import ChatHistory
from .knowledge import load_documents, split_documents
from .store import VectorStore

SENTENCE_RE = re.compile(r"[^。！？；\n]+[。！？；]?")
GREETINGS = {"你好", "您好", "hi", "hello", "在吗", "在么", "嗨", "客服"}


def _resolve_chunk_id(hits: list[dict]) -> list[dict]:
    return hits


def _grams(text: str) -> set[str]:
    """中文按字符二元组切分，用于问题与句子的重合度计算。"""
    clean = re.sub(r"[\s，。！？、；：（）“”‘’·,.!?;:()\[\]【】]", "", text)
    if len(clean) < 2:
        return set(clean)
    return {clean[i : i + 2] for i in range(len(clean) - 1)}


def _split_sentences(text: str) -> list[str]:
    sentences = []
    for sentence in SENTENCE_RE.findall(text):
        sentence = re.sub(r"^(问|答)[：:]\s*", "", sentence.strip())
        if sentence:
            sentences.append(sentence)
    return sentences


def _pick_sentences(question: str, hits: list[dict], limit: int = 4) -> list[tuple[dict, str]]:
    q_grams = _grams(question)
    candidates: list[tuple[float, int, int, dict, str]] = []
    # 仅从最相关的两段中抽取句子，避免引入弱相关章节的噪声
    for rank, hit in enumerate(hits[:2]):
        for order, sentence in enumerate(_split_sentences(hit["text"])):
            if len(sentence) < 8:
                continue
            overlap = len(q_grams & _grams(sentence)) / max(len(q_grams), 1)
            if overlap <= 0:
                continue
            score = overlap * 0.65 + hit["score"] * 0.35 - rank * 0.04
            candidates.append((score, rank, order, hit, sentence))

    if not candidates:  # 问题与原文用词差异较大时退化为整段回答
        return [(hits[0], hits[0]["text"])]

    candidates.sort(key=lambda x: x[0], reverse=True)
    picked = candidates[:limit]
    picked.sort(key=lambda x: (x[1], x[2]))  # 按原文顺序还原
    return [(item[3], item[4]) for item in picked]


class RagEngine:
    def __init__(
        self,
        kb_dir: Path = KNOWLEDGE_DIR,
        vector_dir: Path = VECTOR_DIR,
        history_dir: Path = HISTORY_DIR,
    ):
        self.kb_dir = Path(kb_dir)
        self.store = VectorStore(vector_dir)
        self.history = ChatHistory(history_dir)
        self.documents = load_documents(self.kb_dir)
        self.chunks = split_documents(self.documents)
        self.embedder: Embedder | None = Embedder.load(EMBEDDER_FILE) if EMBEDDER_FILE.exists() else None

    # ------------------------------------------------------------------ 索引
    def is_ready(self) -> bool:
        return self.embedder is not None and self.store.count() > 0

    def ensure_ready(self) -> None:
        if not self.is_ready():
            self.build_index()

    def build_index(self) -> dict:
        self.documents = load_documents(self.kb_dir)
        self.chunks = split_documents(self.documents)
        # 向量化时拼接标题与章节，提升召回命中率
        texts = [f"{c.title} {c.section}\n{c.text}" for c in self.chunks]
        embedder = Embedder.fit(texts)
        vectors = embedder.encode(texts)
        embedder.save(EMBEDDER_FILE)

        self.store.reset()
        self.store.add_chunks(self.chunks, vectors, embedder.name)
        self.embedder = embedder
        return {
            "documents": len(self.documents),
            "chunks": len(self.chunks),
            "dim": embedder.dim,
            "model": embedder.name,
        }

    # ------------------------------------------------------------------ 检索
    def retrieve(self, question: str, top_k: int = DEFAULT_TOP_K) -> list[dict]:
        self.ensure_ready()
        vector = self.embedder.encode([question])[0]
        return self.store.query(vector, top_k)

    # ------------------------------------------------------------------ 问答
    def ask(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        threshold: float = DEFAULT_THRESHOLD,
        session_id: str = "default",
    ) -> dict:
        started = time.perf_counter()
        question = question.strip()

        if question in GREETINGS:
            answer = (
                "您好，我是云栖智能客服「小栖」🤖\n\n"
                "我可以基于官方知识库为您解答：产品咨询、退换货、保修维修、物流配送、"
                "支付发票、会员积分、账号隐私、设备配网等问题。\n\n"
                "请直接输入您的问题，例如「智能门锁保修多久？」「怎么开发票？」"
            )
            hits, mode = [], "greeting"
        else:
            hits = self.retrieve(question, top_k)
            best = hits[0]["score"] if hits else 0.0
            if not hits or best < threshold:
                answer = (
                    f"抱歉，知识库中暂未找到与「{question}」高度相关的内容。\n\n"
                    f"您可以：\n"
                    f"1. 换一种说法再问一次，例如「门锁怎么安装」「发票怎么开」；\n"
                    f"2. 回复「转人工」，由人工客服为您跟进；\n"
                    f"3. 拨打客服热线 {HOTLINE}（每日 08:00–22:00）。"
                )
                mode = "fallback"
            else:
                answer = self._compose(question, hits)
                mode = "rag"

        latency_ms = (time.perf_counter() - started) * 1000
        self.history.append(session_id, question, answer, hits, latency_ms, mode)
        return {
            "answer": answer,
            "hits": hits,
            "latency_ms": round(latency_ms, 1),
            "mode": mode,
        }

    def _compose(self, question: str, hits: list[dict]) -> str:
        picked = _pick_sentences(question, hits, limit=4)
        primary = picked[0][0] if picked else hits[0]
        lines = [f"根据知识库《{primary['title']}》中的「{primary['section']}」，为您解答：", ""]
        for idx, (_, sentence) in enumerate(picked, 1):
            lines.append(f"{idx}. {sentence}")

        sources = []
        for hit in hits:
            label = f"《{hit['title']}》· {hit['section']}（相似度 {hit['score']:.3f}）"
            if label not in sources:
                sources.append(label)
        lines += ["", "**参考来源**："]
        lines += [f"- {s}" for s in sources[:3]]
        lines += ["", f"如仍有疑问，可回复「转人工」或拨打客服热线 {HOTLINE}。"]
        return "\n".join(lines)
