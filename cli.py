import argparse
import json
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

from rag.loader import load_documents
from rag.hybrid_rag import HybridRAG
from rag.naive_rag import NaiveRAG


def print_result(result: dict) -> None:
    print(f"\n--- [{result['mode'].upper()} RAG] ({result['latency_ms']} ms) ---")
    print(f"Answer: {result['answer']}\n")
    print("Top Retrieved Docs:")
    for i, doc in enumerate(result["retrieved_docs"], start=1):
        print(f"  {i}. {doc['doc_id']} - {doc['title']} ({doc['category']})")


def compare_question(naive: NaiveRAG, hybrid: HybridRAG, question: str) -> None:
    naive_res = naive.query(question)
    hybrid_res = hybrid.query(question)
    print_result(naive_res)
    print_result(hybrid_res)


def run_eval(naive: NaiveRAG, hybrid: HybridRAG) -> None:
    queries = json.loads(Path("data/eval_queries.json").read_text(encoding="utf-8"))
    scores = {"naive": {"hit1": 0, "hit3": 0}, "hybrid": {"hit1": 0, "hit3": 0}}

    for q in queries:
        expected = q["expected_doc_id"]
        n_ids = [d["doc_id"] for d in naive.query(q["question"])["retrieved_docs"]]
        h_ids = [d["doc_id"] for d in hybrid.query(q["question"])["retrieved_docs"]]

        scores["naive"]["hit1"] += int(n_ids[:1] == [expected])
        scores["naive"]["hit3"] += int(expected in n_ids)
        scores["hybrid"]["hit1"] += int(h_ids[:1] == [expected])
        scores["hybrid"]["hit3"] += int(expected in h_ids)

        print(
            f"\n[{q['id']} | {q['type']}] {q['question']}\n"
            f"  Expected: {expected}\n"
            f"  Naive : {n_ids} {'✅' if n_ids[:1] == [expected] else '❌'}\n"
            f"  Hybrid: {h_ids} {'✅' if h_ids[:1] == [expected] else '❌'}"
        )

    total = len(queries)
    print("\n=== EVALUATION SUMMARY ===")
    print(f"Naive  RAG -> Hit@1: {scores['naive']['hit1']}/{total} | Recall@3: {scores['naive']['hit3']}/{total}")
    print(f"Hybrid RAG -> Hit@1: {scores['hybrid']['hit1']}/{total} | Recall@3: {scores['hybrid']['hit3']}/{total}")


def main() -> None:
    load_dotenv(override=True)

    parser = argparse.ArgumentParser(description="HyNaRAG CLI (Naive vs Hybrid)")
    parser.add_argument("--eval", action="store_true", help="Run evaluation benchmark")
    parser.add_argument("-q", "--question", type=str, help="Compare both on a single question")
    args = parser.parse_args()

    print("Loading & embedding documents once...")
    docs = load_documents()
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = InMemoryVectorStore.from_documents(docs, embeddings)

    naive = NaiveRAG(docs, top_k=3, vector_store=vector_store)
    hybrid = HybridRAG(docs, top_k=3, vector_store=vector_store)

    if args.eval:
        run_eval(naive, hybrid)
    elif args.question:
        compare_question(naive, hybrid, args.question)
    else:
        print("HyNaRAG ready! Type 'exit' to quit.")
        while True:
            question = input("\nQuestion: ").strip()
            if question.lower() in {"exit", "quit", ""}:
                break
            compare_question(naive, hybrid, question)


if __name__ == "__main__":
    main()