import os
from bs4 import BeautifulSoup
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

from config import (
    GROQ_API_KEY,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
)

os.environ["GROQ_API_KEY"] = GROQ_API_KEY


def build_llm() -> ChatOllama:
    return ChatOllama(
        model="phi3:mini",
        temperature=LLM_TEMPERATURE,
        num_ctx=3072,
    )


def html_table_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for tr in soup.find_all("tr"):
        cells = tr.find_all(["td", "th"])
        row = [cell.get_text(strip=True) for cell in cells]
        rows.append(" | ".join(row))
    return "\n".join(rows)


def build_summarize_chain(llm: ChatOllama):
    prompt_text = """
You are an assistant tasked with summarizing tables and text.
Give a detailed summary of the table or text.

Respond only with the summary and an answer, no additional comment.
Do not start your message by saying "Here is a summary" or anything like that.
Just give the summary as it is.

Table or text chunk: {element}
"""
    prompt = ChatPromptTemplate.from_template(prompt_text)
    return {"element": lambda x: x} | prompt | llm | StrOutputParser()


def summarize_tables(tables: list, llm: ChatOllama) -> tuple[list[str], list[str]]:
    chain = build_summarize_chain(llm)
    tables_html = [table.metadata.text_as_html for table in tables]
    summaries = chain.batch(tables_html, {"max_concurrency": 1})
    return summaries, tables_html


def describe_images(image_data: list[dict], llm: ChatOllama) -> list[dict]:
    desc_prompt = ChatPromptTemplate.from_template(
        "Based on the filename '{filename}' which was extracted, "
        "provide a brief 1-2 sentence description of what this image likely shows. "
        "Respond only with the description."
    )
    desc_chain = {"filename": lambda x: x} | desc_prompt | llm | StrOutputParser()

    results = []
    for img_info in image_data:
        fname = os.path.basename(img_info["path"])
        desc = desc_chain.invoke(fname)
        results.append({
            "path": img_info["path"],
            "description": desc,
            "source": img_info["source"],
        })
        print(f"{fname}: {desc[:100]}...")

    return results


def summarize_texts(texts: list, llm: ChatOllama) -> list[str]:
    chain = build_summarize_chain(llm)
    summaries = []
    
    print(f"  → Summarizing {len(texts)} text chunks...")
    for i, text_el in enumerate(texts):
        try:
            if len(text_el.text) < 150:
                summaries.append(text_el.text)
                continue
                
            summary = chain.invoke(text_el.text)
            summaries.append(summary)
            if (i + 1) % 5 == 0:
                print(f"    [Ollama] Processed {i + 1}/{len(texts)} chunks...")
        except Exception as e:
            print(f"    ⚠️ Warning: Failed to summarize chunk {i}: {e}")
            summaries.append(text_el.text)
            
    return summaries