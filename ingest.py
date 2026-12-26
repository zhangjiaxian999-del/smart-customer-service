"""构建向量知识库（离线执行一次即可）。

用法：
    python ingest.py
输出：data/vector_db 下的 Chroma 持久化数据与 embedder.joblib
"""

from src.rag import RagEngine


def main() -> None:
    engine = RagEngine()
    stats = engine.build_index()
    print("=" * 56)
    print("向量知识库构建完成")
    print(f"  文档数量   : {stats['documents']}")
    print(f"  知识片段   : {stats['chunks']}")
    print(f"  向量维度   : {stats['dim']}")
    print(f"  向量模型   : {stats['model']}")
    print(f"  集合信息   : {engine.store.collection_info()}")
    print("=" * 56)


if __name__ == "__main__":
    main()
