import time
import shutil
import os
from config import PDF_FILES, MANIFEST_FILE, STORE_PATH, CHROMA_DIR
from ingest.cache_utils import get_pdf_hashes, should_reingest, save_manifest, save_store, load_store
from ingest.pdf_parser import ingest_pdfs
from ingest.image_utils import save_images_from_elements
from summarize.summarizer import build_llm, summarize_tables, describe_images, summarize_texts
from vectorstore.store import build_stores
from rag.query import ask


def main() -> None:
    current_hashes = get_pdf_hashes(PDF_FILES)
    changed_files, unchanged_files = should_reingest(current_hashes, MANIFEST_FILE, STORE_PATH)

    print("=" * 60)
    print("\nInitialising LLM...")
    llm = build_llm()

    if not changed_files:
        print("\nNo changes detected in PDFs. Loading cached vectorstore and docstore...")
        vectorstore, _ = build_stores([], [], [], [])
        store = load_store(STORE_PATH)
        print("  → Cache loaded successfully")
    else:
        if not unchanged_files:
            print(f"\nFirst run or all files changed. Ingesting {len(changed_files)} PDF(s)...")
            if os.path.exists(CHROMA_DIR):
                print(f"  → Clearing existing vectorstore at {CHROMA_DIR}")
                shutil.rmtree(CHROMA_DIR)
            store = None
        else:
            print(f"\nIncremental update. {len(changed_files)} new/changed PDF(s) | {len(unchanged_files)} unchanged.")
            print("  → Loading existing docstore...")
            store = load_store(STORE_PATH)

        tables, texts, raw_images = ingest_pdfs(changed_files)
        print(f"  → {len(tables)} tables | {len(texts)} text elements | {len(raw_images)} images")

        print("\nDecoding and saving images...")
        image_data = save_images_from_elements(raw_images)
        print(f"  → {len(image_data)} image(s) saved to disk")

        print("\nSummarizing tables...")
        table_summaries, tables_html = summarize_tables(tables, llm)
        print(f"  → {len(table_summaries)} table summaries generated")

        print("\nDescribing images...")
        image_desc = describe_images(image_data, llm)
        print(f"  → {len(image_desc)} image description(s) generated")

        print("\nSummarizing texts...")
        text_summaries = summarize_texts(texts, llm)
        print(f"  → {len(text_summaries)} text summaries generated")

        print("\nPausing briefly to manage rate limits...")
        time.sleep(2)

        print("\nUpdating vectorstore...")
        vectorstore, store = build_stores(
            tables, tables_html, table_summaries, image_desc, texts, text_summaries,
            existing_store=store
        )
        
        print("\nSaving cache state...")
        save_manifest(MANIFEST_FILE, current_hashes)
        save_store(store, STORE_PATH)
        print(f"  → Vectorstore updated and saved")

    questions = [
        "Compare the computational complexity of self-attention vs recurrent layers.",
        "Display every image in the pdf.",
        "do you accept debit cards?",
        "what were the expenses of supplies in 2001?"
    ]

    print("\n" + "=" * 60)
    for question in questions:
        print(f"\nQ: {question}")
        answer = ask(question, llm, vectorstore, store)
        print(f"\nA: {answer}")
        print("-" * 60)


if __name__ == "__main__":
    main()
