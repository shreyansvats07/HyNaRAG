import time 
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from typing import Optional

PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful engineering assistant.
Answer the question using ONLY the context below. If the context does not contain the answer, say you don't know.

Context:
{context}

Question: {question}
Answer:"""
)

class NaiveRAG:
    def __init__ (
            self,
            documents: list[Document],
            top_k : int = 3,
            vector_store: Optional[InMemoryVectorStore] = None,
    ):
        self.top_k = top_k

        # Dense-only semantic retriever (no BM25)
        if vector_store is None:
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
            vector_store = InMemoryVectorStore.from_documents(documents, embeddings)

        self.retriever = vector_store.as_retriever(search_kwargs={"k": top_k})

        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.chain = PROMPT | llm | StrOutputParser()

    def query(self, question: str) -> dict:
        start = time.perf_counter()

        docs = self.retriever.invoke(question)[: self.top_k]

        context = "\n\n---\n\n".join(
            f"[{d.metadata.get('doc_id')}] {d.page_content}" for d in docs
        )
        answer = self.chain.invoke({"context": context, "question": question})

        latency_ms = round((time.perf_counter() - start) * 1000, 1)

        return {
            "mode": "naive",
            "question": question,
            "answer": answer,
            "retrieved_docs": [
                {
                    "doc_id": d.metadata.get("doc_id"),
                    "title": d.metadata.get("title"),
                    "category": d.metadata.get("category"),
                    "snippet": d.page_content[:140] + "...",
                }
                for d in docs
            ],
            "latency_ms": latency_ms,
        }