"""全局配置：路径、集合名、检索默认参数。"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
KNOWLEDGE_DIR = DATA_DIR / "knowledge"
VECTOR_DIR = DATA_DIR / "vector_db"
HISTORY_DIR = DATA_DIR / "history"

EMBEDDER_FILE = VECTOR_DIR / "embedder.joblib"

# Chroma 集合名
KB_COLLECTION = "kb_chunks"            # 知识片段 + 向量
META_COLLECTION = "embedding_metadata"  # 向量元数据

# 向量维度（SVD 降维目标维度，语料过少时会自动下调）
EMBED_DIM = 256

# 检索默认参数
DEFAULT_TOP_K = 4
DEFAULT_THRESHOLD = 0.30

APP_TITLE = "云栖智能 · 智能客服系统"
HOTLINE = "400-880-1688"
