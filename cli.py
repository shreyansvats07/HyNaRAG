import argparse
import json
from pathlib import Path
from dotenv import load_dotenv

from rag.loader import load_documents
from rag.hybrid_rag import HybridRAG

load_dotenv(override=True)

def print_result(result: dict) -> None:
    print(f"\n[{result['mode'].upper()} RAG] ({result['latency_ms']} ms)")
    print(f"Answer: {result['answer']}\n")
    print("Top Retrieved Docs:")
    for i, doc in enumerate(result["retrieved_docs"], start=1):
        print(f"  {i}. {doc['doc_id']} - {doc['title']} ({doc['category']})")


def run_eval(hybrid: HybridRAG) -> None:
    queries = json.loads(Path("data/eval_queries.json").read_text(encoding="utf-8"))
    hits_at_1 = 0
    hits_at_3 = 0

    for q in queries:
        res = hybrid.query(q["question"])
        retrieved_ids = [d["doc_id"] for d in res["retrieved_docs"]]
        expected = q["expected_doc_id"]

        hit1 = retrieved_ids[:1] == [expected]
        hit3 = expected in retrieved_ids
        hits_at_1 += int(hit1)
        hits_at_3 += int(hit3)

        status = "HIT@1" if hit1 else ("HIT@3" if hit3 else "MISS")
        print(
            f"[{status}] ({q['type']}) {q['question']}\n"
            f"   Expected: {expected} | Got: {retrieved_ids}"
        )

    total = len(queries)
    print(f"\nSummary -> Hit@1: {hits_at_1}/{total} | Recall@3: {hits_at_3}/{total}")


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="HyNaRAG CLI")
    parser.add_argument("--eval", action="store_true", help="Run evaluation queries")
    parser.add_argument("-q", "--question", type=str, help="Ask a single question")
    args = parser.parse_args()

    print("Indexing documents...")
    docs = load_documents()
    hybrid = HybridRAG(docs, top_k=3)

    if args.eval:
        run_eval(hybrid)
    elif args.question:
        print_result(hybrid.query(args.question))
    else:
        print("Hybrid RAG ready! Type 'exit' to quit.")
        while True:
            question = input("\nQuestion: ").strip()
            if question.lower() in {"exit", "quit", ""}:
                break
            print_result(hybrid.query(question))


if __name__ == "__main__":
    main()