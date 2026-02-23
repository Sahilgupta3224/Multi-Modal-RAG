import os
import json
import hashlib
import pickle
from langchain_core.stores import InMemoryStore

def get_file_hash(file_path: str) -> str:
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def get_pdf_hashes(pdf_files: list[str]) -> dict[str, str]:
    return {pdf: get_file_hash(pdf) for pdf in pdf_files if os.path.exists(pdf)}

def save_manifest(manifest_file: str, hashes: dict[str, str]):
    os.makedirs(os.path.dirname(manifest_file), exist_ok=True)
    with open(manifest_file, "w") as f:
        json.dump(hashes, f, indent=4)

def load_manifest(manifest_file: str) -> dict[str, str]:
    if not os.path.exists(manifest_file):
        return {}
    try:
        with open(manifest_file, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return {}

def should_reingest(current_hashes: dict[str, str], manifest_file: str, store_path: str) -> tuple[list[str], list[str]]:
    if not os.path.exists(store_path) or not os.path.exists(manifest_file):
        return list(current_hashes.keys()), []
    
    past_hashes = load_manifest(manifest_file)
    
    changed = []
    unchanged = []
    
    for pdf_path, current_h in current_hashes.items():
        if pdf_path not in past_hashes or past_hashes[pdf_path] != current_h:
            changed.append(pdf_path)
        else:
            unchanged.append(pdf_path)
            
    return changed, unchanged

def save_store(store: InMemoryStore, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(store, f)

def load_store(path: str) -> InMemoryStore:
    with open(path, "rb") as f:
        return pickle.load(f)

def get_chunk_cache_path(file_path: str, chunks_dir: str) -> str:
    f_hash = get_file_hash(file_path)
    return os.path.join(chunks_dir, f"{f_hash}.pkl")

def save_chunks(chunks: list, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(chunks, f)

def load_chunks(path: str) -> list:
    with open(path, "rb") as f:
        return pickle.load(f)