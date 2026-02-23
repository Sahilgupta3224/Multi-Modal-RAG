import os
from dotenv import load_dotenv

load_dotenv()
GROQ_API_KEY: str = os.environ["GROQ_API_KEY"]
LLM_MODEL: str = "llama-3.1-8b-instant"
LLM_TEMPERATURE: float = 0.3
LLM_MAX_TOKENS: int = 1000

EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
OUTPUT_ROOT: str = "./content"
CHROMA_DIR: str = "./chroma_db"
CACHE_DIR: str = "./cache"
CHUNKS_DIR: str = os.path.join(CACHE_DIR, "chunks")
STORE_PATH: str = os.path.join(CACHE_DIR, "docstore.pkl")
MANIFEST_FILE: str = os.path.join(CACHE_DIR, "manifest.json")
PDF_FILES: list[str] = [
    r"C:\Users\ASUS\Desktop\MultiRag\content\attention.pdf",
    r"C:\Users\ASUS\Desktop\MultiRag\content\Restaurant.pdf",
    r"C:\Users\ASUS\Desktop\MultiRag\content\accounting.pdf",
]

CHUNK_MAX_CHARACTERS: int = 2000
CHUNK_COMBINE_UNDER_N_CHARS: int = 300
CHUNK_NEW_AFTER_N_CHARS: int = 1500
RETRIEVAL_K: int = 2
CHROMA_COLLECTION: str = "multimodal_rag"
DOC_ID_KEY: str = "doc_id"
