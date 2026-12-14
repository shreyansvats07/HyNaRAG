# Dense Retriever (InMemoryVectorStore + OpenAIEmbeddings): Converts text into vectors and finds semantically similar chunks.
# Sparse Retriever (BM25Retriever): Scores chunks by exact keyword/term frequency (great for ERR-4092, CVE-2025-1842, Kestrel-9, flags).
# Fusion (EnsembleRetriever): Combines the ranked lists from both retrievers using Reciprocal Rank Fusion (RRF) (weights=[0.5, 0.5]).
# Generation (ChatOpenAI): Passes the top fused chunks into a grounded prompt so the LLM answers strictly from retrieved context.

import time
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful engineering assistant.
Answer the question using ONLY the context below. If the context does not contain the answer, say you don't know.

Context:
{context}

Question: {question}
Answer:"""
)


class HybridRAG:
    def __init__(
        self,
        documents: list[Document],
        top_k: int = 3,
        dense_weight: float = 0.5,
        sparse_weight: float = 0.5,
    ):
        self.top_k = top_k
        # 1. Dense semantic retriever (OpenAI embeddings)
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        vector_store = InMemoryVectorStore.from_documents(documents, embeddings)
        dense_retriever = vector_store.as_retriever(search_kwargs={"k": top_k})

        # 2. Sparse keyword retriever (BM25)
        bm25_retriever = BM25Retriever.from_documents(documents, k=top_k)

        # 3. Hybrid fusion using Reciprocal Rank Fusion (RRF)
        self.retriever = EnsembleRetriever(
            retrievers=[dense_retriever, bm25_retriever],
            weights=[dense_weight, sparse_weight],
        )

        # 4. OpenAI LLM chain
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.chain = PROMPT | llm | StrOutputParser()

    def query(self, question: str) -> dict:
        start = time.perf_counter()

        #retrieve & keep top_k fused documents
        docs = self.retriever.invoke(question)[: self.top_k]

        context = "\n\n---\n\n".join(
            f"[{d.metadata.get('doc_id')}] {d.page_content}" for d in docs
        )
        answer = self.chain.invoke({"context": context, "question": question})

        latency_ms = round((time.perf_counter() - start) * 1000, 1)

        return {
                        "mode": "hybrid",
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