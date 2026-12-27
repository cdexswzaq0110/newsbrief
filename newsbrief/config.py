"""所有路徑、版本與門檻集中在這裡，方便重現實驗。"""
import os
from uuid import uuid4
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DUMP = ROOT / "data/raw/zhwikinews-20261201-pages-articles.xml.bz2"
DUMP_SHA1 = "676c686b5bd238b1dcb10a222cfed77739454630"  # 維基媒體公布的校驗碼
DB = ROOT / "data/news.duckdb"            # 文章與相關新聞（唯讀使用）
TRACK_DB = ROOT / "data/tracking.duckdb"  # 每次使用的紀錄
VECTORS = ROOT / "data/vectors.npy"
RUNTIME = Path(os.getenv("NEWS_RUNTIME", ROOT / ".runtime"))
RESULTS = Path(os.getenv("NEWS_RESULTS", RUNTIME / "evaluations" / uuid4().hex))
EMBED_MODEL = ROOT / "models/bge-small-zh-v1.5"
LLM_MODEL = ROOT / "models/Qwen2.5-1.5B-Instruct"
MULTILINGUAL_MODEL = ROOT / "models/e5-small"   # 查證用：中文主張找英文公告
CLAIM_MODEL = Path(os.getenv("NEWS_CLAIM_MODEL", ROOT / "models/claim-nli"))   # 查證用：判斷支持、矛盾或證據不足。訓練中的候選模型用環境變數指定
EXAM_FALSE_SUPPORT, EXAM_ERROR = 3 / 44, 17 / 74  # 新考卷的錯誤支持率和總錯誤率，監控拿來當平常的水準

SEED = 42
# 用時間切資料：較早的調參數，較新的只用來報告成績
TEST_FROM = "2021-01-01"

SEARCH = dict(DENSE_WEIGHT=0.4, RECENCY_WEIGHT=0.5, RECENCY_DAYS=365,
              MIN_SIMILARITY=0.47, MAX_GAP=0.10)
SECOND_AT = 0.30
CLASSIFIER_C = 10
VERIFY_COVERAGE, VERIFY_SIMILARITY = 0.30, 0.60
