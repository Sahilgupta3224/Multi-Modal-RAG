import uuid

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.stores import InMemoryStore
from langchain_community.embeddings import HuggingFaceEmbeddings

from config import (
    EMBEDDING_MODEL,
    CHROMA_DIR,
    CHROMA_COLLECTION,
    DOC_ID_KEY,
    RETRIEVAL_K,
)
from summarize.summarizer import html_table_to_text


def build_stores(
    tables: list,
    tables_html: list[str],
    table_summaries: list[str],
    image_desc: list[dict],
    texts: list = None,
    text_summaries: list[str] = None,
    existing_store: InMemoryStore = None,
) -> tuple[Chroma, InMemoryStore]:
    texts = texts or []
    text_summaries = text_summaries or []
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vectorstore = Chroma(
        collection_name=CHROMA_COLLECTION,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )
    store = existing_store if existing_store is not None else InMemoryStore()

    docs_to_embed: list[Document] = []
    store_pairs: list[tuple[str, Document]] = []

    for i, (summary, html) in enumerate(zip(table_summaries, tables_html)):
        doc_id = str(uuid.uuid4())
        clean_text = html_table_to_text(html)
        table_source = tables[i].metadata.source

        parent = Document(
            page_content=clean_text,
            metadata={DOC_ID_KEY: doc_id, "type": "table", "source": table_source},
        )
        store_pairs.append((doc_id, parent))

        child = Document(
            page_content=summary,
            metadata={DOC_ID_KEY: doc_id, "type": "table_summary", "source": table_source},
        )
        docs_to_embed.append(child)

    for img_info in image_desc:
        doc_id = str(uuid.uuid4())

        parent = Document(
            page_content=img_info["description"],
            metadata={
                DOC_ID_KEY: doc_id,
                "type": "image",
                "image_path": img_info["path"],
                "source": img_info["source"],
            },
        )
        store_pairs.append((doc_id, parent))

        child = Document(
            page_content=img_info["description"],
            metadata={DOC_ID_KEY: doc_id, "type": "image_description", "source": img_info["source"]},
        )
        docs_to_embed.append(child)

    for i, text_el in enumerate(texts):
        raw_text = text_el.text.strip()
        if not raw_text:
            continue

        doc_id = str(uuid.uuid4())
        text_source = getattr(text_el.metadata, "source", "unknown")

        parent = Document(
            page_content=raw_text,
            metadata={DOC_ID_KEY: doc_id, "type": "text", "source": text_source},
        )
        store_pairs.append((doc_id, parent))

        summary_content = text_summaries[i] if i < len(text_summaries) else raw_text
        child = Document(
            page_content=summary_content,
            metadata={DOC_ID_KEY: doc_id, "type": "text_summary", "source": text_source},
        )
        docs_to_embed.append(child)

    if store_pairs:
        store.mset(store_pairs)
    if docs_to_embed:
        vectorstore.add_documents(docs_to_embed)

    return vectorstore, store


def retrieve(
    query: str,
    vectorstore: Chroma,
    store: InMemoryStore,
    k: int = RETRIEVAL_K,
) -> dict:
    sub_docs = vectorstore.similarity_search(query, k=k)
    doc_ids = list(set(doc.metadata[DOC_ID_KEY] for doc in sub_docs))
    parents = store.mget(doc_ids)

    context: dict = {"tables": [], "texts": [], "images": []}

    for doc in parents:
        if doc is None:
            continue
        doc_type = doc.metadata.get("type", "text")
        doc_source = doc.metadata.get("source", "unknown")

        if doc_type == "table":
            context["tables"].append({"content": doc.page_content, "source": doc_source})
        elif doc_type == "image":
            context["images"].append({
                "path": doc.metadata.get("image_path", ""),
                "description": doc.page_content,
                "source": doc_source,
            })
        else:
            context["texts"].append({"content": doc.page_content, "source": doc_source})

    return context