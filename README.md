# 云栖智能 · 智能客服系统（RAG + 向量知识库）

一个基于 **Streamlit + ChromaDB + RAG** 的智能客服系统：用户提问后先在向量知识库中做语义检索，
再基于命中片段组织答案，并给出可追溯的引用来源与向量元数据。

## 功能

- **Streamlit 前端主页面**：品牌横幅、运行指标、侧边栏检索参数（Top-K / 相似度阈值）、聊天式问答。
- **RAG 知识库问答**：文本分块 → 向量化 → ChromaDB 检索 → 片段级答案组织，回答附带来源与相似度。
- **向量库 embedding_metadata**：为每条向量保存 `chunk_id / doc_id / 维度 / 范数 / 模型 / 向量摘要 / 生成时间` 等元数据，支持表格浏览、单条向量可视化与 JSON 导出。
- **对话记录**：问答日志落盘（JSONL），页面内可回看、统计并导出 CSV。
- **未命中兜底**：相似度低于阈值时给出换问法建议与人工客服入口。

## 目录结构

```
.
├── app.py                      # Streamlit 前端
├── ingest.py                   # 构建向量知识库（离线执行）
├── requirements.txt
├── src/
│   ├── config.py               # 路径与检索参数
│   ├── knowledge.py            # 文档加载与标题级分块
│   ├── embedder.py             # 向量化模型（TF-IDF + SVD，离线可用）
│   ├── store.py                # ChromaDB 向量库与 embedding_metadata 封装
│   ├── rag.py                  # 检索 + 答案组织
│   └── history.py              # 对话记录持久化
└── data/
    ├── knowledge/              # 客服知识库文档（Markdown）
    ├── vector_db/              # Chroma 持久化目录（可由 ingest.py 重建）
    └── history/                # 对话记录 JSONL
```

## 快速开始

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows；macOS/Linux 用 source .venv/bin/activate
pip install -r requirements.txt

python ingest.py                  # 首次构建向量知识库
streamlit run app.py              # 启动前端，默认 http://localhost:8501
```

## 向量化方案

为满足离线运行（不依赖外网模型权重）与中文短文本检索需求，采用：

1. `TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3))` 提取字符 n-gram 特征；
2. `TruncatedSVD` 做潜在语义分析（LSA）降维到稠密向量，维度上限 256、实际取 `min(256, 分块数-1)`；
3. L2 归一化后写入 ChromaDB，检索使用余弦相似度（归一化向量的 L2 距离换算）。

`embedding_metadata` 集合记录每条向量的 `dim / norm / model / digest / created_at`，
便于核查向量是否一致、是否重复，以及检索结果的来源定位。

## 说明

- 答案由检索到的知识片段拼接组织（抽取式 RAG）。如需接入大模型，可在 `src/rag.py`
  的 `_compose` 处替换为 LLM 调用，检索结果（`hits`）可直接作为上下文。
- 知识库内容为演示用的虚构客服资料，可直接替换 `data/knowledge/*.md` 后点击
  「重建向量库」或重新执行 `python ingest.py`。
