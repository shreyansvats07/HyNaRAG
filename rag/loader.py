import json
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_documents(
    corpus_path: str = "data/corpus.json",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[Document]:
    raw_docs = json.loads(Path(corpus_path).read_text(encoding="utf-8"))

    docs = [
        Document(
            page_content=f"{item['title']}\n\n{item['content']}",
            metadata={
                "doc_id": item["id"],
                "title": item["title"],
                "category": item["category"],
            },
        )
        for item in raw_docs
    ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(docs)