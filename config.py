from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
DOCS_DIR = BASE_DIR / "docs"
SRC_DIR = BASE_DIR / "src"
OUTPUT_DIR = BASE_DIR / "output"
CHROMADB_DIR = BASE_DIR / "chroma_db"

for path in [DATA_DIR, DOCS_DIR, OUTPUT_DIR, CHROMADB_DIR]:
    path.mkdir(parents=True, exist_ok=True)

DEFAULT_PARAGRAPH_DELTA_Y = 12.0  # Vertical spacing threshold for paragraph splitting (pt)
HEADER_GAMMA_LEVEL_1 = 1.5        # Font size ratio threshold for H1 headers
HEADER_GAMMA_LEVEL_2 = 1.2        # Font size ratio threshold for H2 headers

OLLAMA_ENDPOINT = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3:8b"
ASYNC_MAX_CONCURRENCY = 4        # asyncio.Semaphore concurrency limit
EXTRACTION_TEMPERATURE = 0.0     # Deterministic decoding for SPO extraction

LEIDEN_RESOLUTION_GAMMA = 0.05   # Constant Potts Model (CPM) resolution parameter
LEIDEN_RANDOM_SEED = 42          # Seed for deterministic community detection
MIN_COMMUNITY_SIZE = 2           # Minimum node count per Leiden community

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
VECTOR_DIMENSION = 384

PROSE_COLLECTION_NAME = "prose_chunks"
COMMUNITY_COLLECTION_NAME = "community_summaries"


RRF_SMOOTHING_K = 60             # Standard Reciprocal Rank Fusion smoothing constant (k)
DEFAULT_ROUTE_TOP_K = 10         # Top candidates per route before fusion
DEFAULT_FINAL_TOP_K = 5          # Final fused candidate count returned to LLM


STREAMLIT_PAGE_TITLE = "SynapseGraph-RAG: Assumption Auditor"
STREAMLIT_PAGE_ICON = "🛡️"
STREAMLIT_LAYOUT = "wide"
