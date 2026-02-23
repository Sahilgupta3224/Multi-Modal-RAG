import os
import json
from datasets import Dataset

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_ollama import ChatOllama
from langchain_community.embeddings import HuggingFaceEmbeddings

from config import (
    PDF_FILES, MANIFEST_FILE, STORE_PATH, CHROMA_DIR,
    EMBEDDING_MODEL, LLM_TEMPERATURE,
)
from ingest.cache_utils import get_pdf_hashes, should_reingest, save_manifest, save_store, load_store
from ingest.pdf_parser import ingest_pdfs
from ingest.image_utils import save_images_from_elements
from summarize.summarizer import build_llm, summarize_tables, describe_images, summarize_texts
from vectorstore.store import build_stores, retrieve
from rag.query import ask, build_rag_chain

from eval.ground_truth import GROUND_TRUTH

def load_or_build_pipeline():
    current_hashes = get_pdf_hashes(PDF_FILES)
    reingest_needed = should_reingest(current_hashes, MANIFEST_FILE, STORE_PATH)

    llm = build_llm()

    if not reingest_needed:
        print("Loading cached pipeline...")
        vectorstore, _ = build_stores([], [], [], [])
        store = load_store(STORE_PATH)
    else:
        print("Building pipeline from scratch...")
        tables, texts, raw_images = ingest_pdfs(PDF_FILES)
        image_data = save_images_from_elements(raw_images)
        table_summaries, tables_html = summarize_tables(tables, llm)
        image_desc = describe_images(image_data, llm)
        text_summaries = summarize_texts(texts, llm)
        vectorstore, store = build_stores(
            tables, tables_html, table_summaries, image_desc, texts, text_summaries
        )
        save_manifest(MANIFEST_FILE, current_hashes)
        save_store(store, STORE_PATH)

    return llm, vectorstore, store


def build_eval_dataset(llm, vectorstore, store) -> Dataset:
    rag_chain = build_rag_chain(llm)
    records = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": [],
    }

    for item in GROUND_TRUTH:
        question = item["question"]
        print(f"  Evaluating: {question[:60]}...")

        ctx = retrieve(question, vectorstore, store)

        context_strings = []
        for t in ctx.get("tables", []):
            context_strings.append(t["content"])
        for t in ctx.get("texts", []):
            context_strings.append(t["content"])
        for img in ctx.get("images", []):
            context_strings.append(img["description"])

        context_str = "\n\n".join(context_strings)
        if len(context_str) > 4000:
            context_str = context_str[:4000] + "... [truncated]"

        try:
            answer = rag_chain.invoke({"context": context_str, "question": question})
        except Exception as e:
            answer = f"Error: {e}"

        records["question"].append(question)
        records["answer"].append(answer)
        records["contexts"].append(context_strings or ["No context retrieved."])
        records["ground_truth"].append(item["ground_truth"])

    return Dataset.from_dict(records)

def main():
    print("=" * 60)
    print("MultiRAG Evaluation")
    print("=" * 60)

    llm, vectorstore, store = load_or_build_pipeline()

    judge_llm = LangchainLLMWrapper(ChatOllama(
        model="phi3:mini",
        temperature=0,
        num_ctx=3072,
    ))
    judge_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    )

    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ]
    for m in metrics:
        m.llm = judge_llm
        m.embeddings = judge_embeddings

    print("\nRunning RAG for each evaluation question...")
    dataset = build_eval_dataset(llm, vectorstore, store)

    print("\nScoring with Ragas metrics...")
    results = evaluate(dataset, metrics=metrics)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    results_dict = results.to_pandas().to_dict(orient="records")
    for record in results_dict:
        print(f"\nQ: {record['question'][:80]}")
        print(f"  Faithfulness:      {record.get('faithfulness', 'N/A'):.3f}")
        print(f"  Answer Relevancy:  {record.get('answer_relevancy', 'N/A'):.3f}")
        print(f"  Context Precision: {record.get('context_precision', 'N/A'):.3f}")
        print(f"  Context Recall:    {record.get('context_recall', 'N/A'):.3f}")

    df = results.to_pandas()
    print("\n" + "─" * 40)
    print("OVERALL AVERAGES:")
    for col in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        if col in df.columns:
            print(f"  {col:<22}: {df[col].mean():.3f}")

    report_path = "eval_results.json"
    with open(report_path, "w") as f:
        json.dump(results_dict, f, indent=2, default=str)
    print(f"\nDetailed results saved to: {report_path}")


if __name__ == "__main__":
    main()
