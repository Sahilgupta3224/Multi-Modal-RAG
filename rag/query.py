import os

from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_chroma import Chroma
from langchain_core.stores import InMemoryStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from vectorstore.store import retrieve


RAG_PROMPT_TEMPLATE = """<|system|>
You are a helpful assistant. Use the following context to answer the question. 
If the information is not in the context, say you don't know. 
Keep your answer concise and cite the source file.
<|user|>
CONTEXT:
{context}

QUESTION: {question}
<|assistant|>
"""


def build_rag_chain(llm: ChatOllama):
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
    return prompt | llm | StrOutputParser()


def ask(
    question: str,
    llm: ChatOllama,
    vectorstore: Chroma,
    store: InMemoryStore,
    k: int = 3,
    show_sources: bool = True,
) -> str:
    try:
        ctx = retrieve(question, vectorstore, store, k=k)
        rag_chain = build_rag_chain(llm)

        context_parts: list[str] = []

        if ctx["tables"]:
            context_parts.append("TABLE DATA:")
            for i, table in enumerate(ctx["tables"]):
                context_parts.append(f"\n[Table {i+1} from {table['source']}]\n{table['content']}")

        if ctx["texts"]:
            context_parts.append("\nTEXT DATA:")
            for i, text in enumerate(ctx["texts"]):
                content = text['content'][:1500] + "..." if len(text['content']) > 1500 else text['content']
                context_parts.append(f"\n[Text {i+1} from {text['source']}]\n{content}")

        if ctx["images"]:
            context_parts.append("\nIMAGE DATA:")
            for i, img in enumerate(ctx["images"]):
                context_parts.append(f"\n[Image {i+1} from {img['source']}] {img['description']}")

        context_str = "\n".join(context_parts)
    
        if len(context_str) > 4000:
            context_str = context_str[:4000] + "... [context truncated for memory]"

        answer = rag_chain.invoke({"context": context_str, "question": question})

        if show_sources:
            for img in ctx["images"]:
                if os.path.exists(img.get("path", "")):
                    print(f"[Image Source] {img['path']}")

        return answer
    except Exception as e:
        return f"Error during RAG query: {e}. Try reducing chunk sizes or retrieval K."