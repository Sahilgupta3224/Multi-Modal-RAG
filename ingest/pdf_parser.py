import os
from unstructured.partition.pdf import partition_pdf

from config import (
    OUTPUT_ROOT,
    CHUNK_MAX_CHARACTERS,
    CHUNK_COMBINE_UNDER_N_CHARS,
    CHUNK_NEW_AFTER_N_CHARS,
    CHUNKS_DIR,
)
from ingest.cache_utils import get_chunk_cache_path, save_chunks, load_chunks


def process_pdf(file_path: str, output_root: str = OUTPUT_ROOT):
    filename = os.path.basename(file_path)
    cache_path = get_chunk_cache_path(file_path, CHUNKS_DIR)

    if os.path.exists(cache_path):
        print(f"  → Loading cached chunks for {filename}")
        return load_chunks(cache_path), filename

    print(f"  → Partitioning {filename} (Hi-Res)...")
    output_path = os.path.join(output_root, filename.replace(".pdf", ""))
    os.makedirs(output_path, exist_ok=True)

    chunks = partition_pdf(
        filename=file_path,
        infer_table_structure=True,
        strategy="hi_res",
        extract_image_block_types=["Image", "Table"],
        image_output_dir_path=output_path,
        extract_image_block_to_payload=True,
        chunking_strategy="by_title",
        max_characters=CHUNK_MAX_CHARACTERS,
        combine_text_under_n_chars=CHUNK_COMBINE_UNDER_N_CHARS,
        new_after_n_chars=CHUNK_NEW_AFTER_N_CHARS,
    )
    
    save_chunks(chunks, cache_path)
    return chunks, filename


def ingest_pdfs(pdf_files: list[str]) -> tuple[list, list, list]:
    all_chunks: list[list] = []

    for pdf in pdf_files:
        print(pdf)
        chunk_list, filename = process_pdf(pdf)
        for c in chunk_list:
            c.metadata.source = filename
        all_chunks.append(chunk_list)

    tables, texts, images = [], [], []

    for chunk_group in all_chunks:
        for chunk in chunk_group:
            source = getattr(chunk.metadata, "source", "unknown")
            if hasattr(chunk.metadata, "orig_elements"):
                for el in chunk.metadata.orig_elements:
                    el.metadata.source = source
                    print(el.category)
                    if el.category == "Table":
                        tables.append(el)
                    elif el.category == "Image":
                        images.append(el)
                    else:
                        texts.append(el)

    return tables, texts, images
