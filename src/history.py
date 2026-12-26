"""对话记录持久化（JSONL），用于「会话记录」页面与统计。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .config import HISTORY_DIR


class ChatHistory:
    def __init__(self, history_dir: Path = HISTORY_DIR):
        self.dir = Path(history_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.file = self.dir / "chat_log.jsonl"

    def append(
        self,
        session_id: str,
        question: str,
        answer: str,
        hits: list[dict],
        latency_ms: float,
        mode: str,
    ) -> None:
        record = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "session_id": session_id,
            "question": question,
            "answer": answer,
            "mode": mode,
            "latency_ms": round(latency_ms, 1),
            "top_score": hits[0]["score"] if hits else 0.0,
            "sources": [
                {
                    "chunk_id": h["chunk_id"],
                    "title": h["title"],
                    "section": h["section"],
                    "score": h["score"],
                }
                for h in hits
            ],
        }
        with self.file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def load_all(self) -> list[dict]:
        if not self.file.exists():
            return []
        records = []
        for line in self.file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return records

    def stats(self) -> dict:
        records = self.load_all()
        if not records:
            return {"total": 0, "avg_latency": 0.0, "avg_score": 0.0, "sessions": 0}
        return {
            "total": len(records),
            "avg_latency": round(sum(r["latency_ms"] for r in records) / len(records), 1),
            "avg_score": round(sum(r["top_score"] for r in records) / len(records), 4),
            "sessions": len({r["session_id"] for r in records}),
        }

    def clear(self) -> None:
        if self.file.exists():
            self.file.unlink()
