"""云栖智能 · 智能客服系统（Streamlit 前端 + RAG + 向量知识库）。

运行：streamlit run app.py
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import APP_TITLE, DEFAULT_THRESHOLD, DEFAULT_TOP_K, HOTLINE
from src.knowledge import load_documents, split_documents
from src.rag import RagEngine

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1280px;}
.hero {background: linear-gradient(120deg, #0f172a 0%, #1d4ed8 58%, #38bdf8 100%);
       border-radius: 18px; padding: 22px 28px; color: #fff; margin-bottom: 16px;
       box-shadow: 0 8px 24px rgba(29,78,216,.18);}
.hero h1 {font-size: 26px; margin: 0 0 6px 0; font-weight: 700; letter-spacing: .5px; color: #fff;}
.hero p {margin: 0; color: #dbeafe; font-size: 13.5px;}
.badge {display: inline-block; background: rgba(255,255,255,.16);
        border: 1px solid rgba(255,255,255,.30); color: #e0f2fe; border-radius: 999px;
        padding: 3px 11px; font-size: 12px; margin-right: 6px; margin-top: 12px;}
[data-testid="stMetric"] {background: #fff; border: 1px solid #e6e8ef; border-radius: 14px;
                          padding: 12px 16px; box-shadow: 0 2px 8px rgba(15,23,42,.04);}
[data-testid="stSidebar"] {background: #f8fafc;}
.welcome {background: #fff; border: 1px dashed #c7d2fe; border-radius: 14px;
          padding: 18px 22px; margin-bottom: 8px;}
.welcome h3 {margin: 0 0 6px 0; font-size: 16px; color: #1e293b;}
.welcome p {margin: 0; color: #475569; font-size: 13.5px; line-height: 1.7;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="正在加载向量知识库…")
def get_engine() -> RagEngine:
    engine = RagEngine()
    engine.ensure_ready()
    return engine


engine = get_engine()
documents = load_documents()
chunks = split_documents(documents)
meta_records = engine.store.meta_records()
vector_dim = int(meta_records[0]["dim"]) if meta_records else 0
history_stats = engine.history.stats()

# ------------------------------------------------------------------ 会话状态
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = "S-" + datetime.now().strftime("%m%d%H%M")

# ------------------------------------------------------------------ 侧边栏
with st.sidebar:
    st.markdown("### 🤖 云栖智能客服")
    st.caption("RAG 检索增强生成 · 向量知识库")
    st.divider()

    st.markdown("**⚙️ 检索参数**")
    top_k = st.slider("Top-K 召回数量", 1, 8, DEFAULT_TOP_K)
    threshold = st.slider("相似度阈值", 0.05, 0.80, DEFAULT_THRESHOLD, 0.05)

    st.markdown("**🗂 当前会话**")
    session_id = st.text_input("会话编号", value=st.session_state.session_id)
    st.session_state.session_id = session_id

    col_a, col_b = st.columns(2)
    if col_a.button("清空对话", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    if col_b.button("重建向量库", width="stretch"):
        with st.spinner("正在重新分块并写入向量库…"):
            engine.build_index()
        get_engine.clear()
        st.success("向量库已重建")
        st.rerun()

    st.divider()
    st.caption("**运行信息**")
    st.caption(f"· 向量模型：{engine.embedder.name if engine.embedder else '-'}")
    st.caption("· 向量集合：kb_chunks / embedding_metadata")
    st.caption(f"· 知识片段：{engine.store.count()} 条")
    st.divider()
    st.caption(f"📞 客服热线 {HOTLINE}")
    st.caption("服务时间：每日 08:00–22:00")

# ------------------------------------------------------------------ 顶部横幅
st.markdown(
    f"""
    <div class="hero">
      <h1>🤖 云栖智能 · 智能客服系统</h1>
      <p>检索增强生成（RAG）｜知识库 {len(documents)} 篇文档 · {len(chunks)} 个知识片段 · {vector_dim} 维语义向量</p>
      <span class="badge">Streamlit 前端</span>
      <span class="badge">ChromaDB 向量库</span>
      <span class="badge">embedding_metadata 可追溯</span>
      <span class="badge">Top-K = {top_k} · 阈值 = {threshold:.2f}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("知识库文档", f"{len(documents)} 篇", help="data/knowledge 下的官方客服资料")
m2.metric("知识片段", f"{len(chunks)} 条", help="按 Markdown 二级标题切分后的片段数")
m3.metric("向量维度", f"{vector_dim} 维", help=engine.embedder.name if engine.embedder else "-")
m4.metric("累计问答", f"{history_stats['total']} 次", help=f"平均响应 {history_stats['avg_latency']} ms")

tab_chat, tab_kb, tab_vec, tab_log = st.tabs(
    ["💬 智能问答", "📚 知识库", "🧬 向量库 embedding_metadata", "🗂 会话记录"]
)


# ------------------------------------------------------------------ 问答逻辑
def ask(question: str) -> None:
    question = question.strip()
    if not question:
        return
    st.session_state.messages.append({"role": "user", "content": question})
    result = engine.ask(question, top_k=top_k, threshold=threshold, session_id=session_id)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "hits": result["hits"],
            "latency_ms": result["latency_ms"],
            "mode": result["mode"],
        }
    )
    st.rerun()


def render_message(message: dict, is_last: bool) -> None:
    is_user = message["role"] == "user"
    with st.chat_message(message["role"], avatar="🧑‍💼" if is_user else "🤖"):
        st.markdown(message["content"])
        hits = message.get("hits") or []
        if hits:
            best = hits[0]["score"]
            with st.expander(
                f"🔍 RAG 检索详情：召回 {len(hits)} 条片段 ｜ 最高相似度 {best:.3f} ｜ "
                f"耗时 {message.get('latency_ms', 0)} ms",
                expanded=is_last,
            ):
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "排名": i,
                                "片段ID": h["chunk_id"],
                                "文档": h["title"],
                                "章节": h["section"],
                                "相似度": h["score"],
                            }
                            for i, h in enumerate(hits, 1)
                        ]
                    ),
                    hide_index=True,
                    width="stretch",
                )
                for i, h in enumerate(hits, 1):
                    st.markdown(
                        f"**[{i}] {h['title']} · {h['section']}**　相似度 `{h['score']:.4f}`"
                    )
                    st.caption(f"{h['text']}")


with tab_chat:
    if not st.session_state.messages:
        st.markdown(
            """
            <div class="welcome">
              <h3>您好，我是云栖智能客服「小栖」</h3>
              <p>我会先从向量知识库中检索最相关的官方资料，再组织答案并标注来源。
              可以从下面的高频问题开始，也可以直接输入您的问题。</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        examples = [
            "智能门锁保修多久？",
            "拆封后的商品还能无理由退货吗？",
            "怎么开具增值税专用发票？",
            "设备连不上 WiFi 怎么排查？",
        ]
        cols = st.columns(4)
        for col, question in zip(cols, examples):
            if col.button(question, width="stretch"):
                ask(question)

    for idx, msg in enumerate(st.session_state.messages):
        render_message(msg, is_last=(idx == len(st.session_state.messages) - 1))

    prompt = st.chat_input("请输入您的问题，例如：发票能重开吗？")
    if prompt:
        ask(prompt)


# ------------------------------------------------------------------ 知识库
with tab_kb:
    st.markdown("#### 📚 知识库文档")
    st.caption("所有文档来自 data/knowledge 目录，按 Markdown 二级标题切分为知识片段后写入向量库。")
    doc_rows = []
    for doc in documents:
        doc_chunks = [c for c in chunks if c.doc_id == doc.doc_id]
        doc_rows.append(
            {
                "文档": doc.title,
                "文件名": Path(doc.source).name,
                "章节数": len(doc.sections),
                "片段数": len(doc_chunks),
                "字数": len(doc.text),
            }
        )
    st.dataframe(pd.DataFrame(doc_rows), hide_index=True, width="stretch")

    st.markdown("#### 🔎 文档原文预览")
    selected_title = st.selectbox("选择文档", [d.title for d in documents], label_visibility="collapsed")
    selected_doc = next(d for d in documents if d.title == selected_title)
    st.markdown(f"**{selected_doc.title}**　`{selected_doc.source}`")
    st.markdown(selected_doc.text)


# ------------------------------------------------------------------ 向量库
with tab_vec:
    st.markdown("#### 🧬 向量知识库 · embedding_metadata")
    st.caption(
        "每个知识片段对应一条向量记录。embedding_metadata 集合保存了向量的来源、维度、"
        "范数、向量摘要与生成时间，便于检索结果溯源与向量质量核查。"
    )

    v1, v2, v3, v4 = st.columns(4)
    v1.metric("向量记录数", f"{len(meta_records)} 条")
    v2.metric("向量维度", f"{vector_dim} 维")
    v3.metric("向量模型", "TF-IDF + SVD" if meta_records else "-")
    v4.metric("相似度度量", "cosine")

    if not meta_records:
        st.warning("向量库为空，请先在侧边栏点击「重建向量库」。")
    else:
        table = pd.DataFrame(
            [
                {
                    "chunk_id": r["chunk_id"],
                    "doc_id": r["doc_id"],
                    "文档标题": r["title"],
                    "章节": r["section"],
                    "分块序号": r["chunk_index"],
                    "字符数": r["char_count"],
                    "维度": r["dim"],
                    "范数": r["norm"],
                    "向量摘要": r["digest"],
                    "生成时间": r["created_at"],
                }
                for r in meta_records
            ]
        )
        st.dataframe(table, hide_index=True, width="stretch", height=420)

        st.markdown("#### 🔬 单条向量详情")
        target = st.selectbox("选择知识片段", [r["chunk_id"] for r in meta_records])
        record = next(r for r in meta_records if r["chunk_id"] == target)

        detail_a, detail_b = st.columns([1, 1.25])
        with detail_a:
            st.markdown(
                f"""
                - **chunk_id**：`{record['chunk_id']}`
                - **doc_id**：`{record['doc_id']}`
                - **文档 / 章节**：{record['title']} · {record['section']}
                - **来源文件**：`{record['source']}`
                - **分块序号**：{record['chunk_index']}
                - **字符数**：{record['char_count']}
                - **向量维度**：{record['dim']}
                - **向量范数**：{record['norm']}
                - **向量模型**：`{record['model']}`
                - **向量摘要（SHA1）**：`{record['digest']}`
                - **生成时间**：{record['created_at']}
                """
            )
            st.caption(f"向量前 8 维预览：{record['vector_preview']}")
        with detail_b:
            raw = engine.store.kb.get(ids=[target], include=["embeddings"])
            vector = raw["embeddings"][0]
            chart_df = pd.DataFrame(
                {"维度": [f"d{i}" for i in range(len(vector))], "数值": vector}
            )
            st.bar_chart(chart_df, x="维度", y="数值", height=258)

        st.download_button(
            "⬇️ 导出 embedding_metadata（JSON）",
            data=engine.store.export_meta_json(),
            file_name="embedding_metadata.json",
            mime="application/json",
        )


# ------------------------------------------------------------------ 会话记录
with tab_log:
    st.markdown("#### 🗂 RAG 对话记录")
    records = engine.history.load_all()
    l1, l2, l3, l4 = st.columns(4)
    l1.metric("问答总数", f"{history_stats['total']} 次")
    l2.metric("会话数", f"{history_stats['sessions']} 个")
    l3.metric("平均响应", f"{history_stats['avg_latency']} ms")
    l4.metric("平均最高相似度", f"{history_stats['avg_score']}")

    if not records:
        st.info("暂无对话记录，去「智能问答」提出第一个问题吧。")
    else:
        log_df = pd.DataFrame(
            [
                {
                    "时间": r["time"],
                    "会话": r["session_id"],
                    "用户问题": r["question"],
                    "模式": {"rag": "知识库检索", "fallback": "未命中", "greeting": "问候"}.get(
                        r["mode"], r["mode"]
                    ),
                    "最高相似度": r["top_score"],
                    "耗时(ms)": r["latency_ms"],
                    "引用片段": "、".join(s["chunk_id"] for s in r["sources"]),
                }
                for r in records
            ]
        )
        st.dataframe(log_df.iloc[::-1], hide_index=True, width="stretch", height=320)

        st.markdown("#### 📝 单条记录回看")
        options = [f"{r['time']}　{r['question']}" for r in records]
        chosen = st.selectbox("选择记录", options, index=len(options) - 1, label_visibility="collapsed")
        record = records[options.index(chosen)]
        st.markdown("**用户问题**")
        st.info(record["question"])
        st.markdown("**系统回答**")
        st.markdown(record["answer"])
        if record["sources"]:
            st.caption(
                "引用来源："
                + "；".join(f"{s['chunk_id']}《{s['title']}·{s['section']}》{s['score']}" for s in record["sources"])
            )

        st.download_button(
            "⬇️ 导出对话记录（CSV）",
            data=log_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="chat_records.csv",
            mime="text/csv",
        )
