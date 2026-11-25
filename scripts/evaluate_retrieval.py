
import asyncio
import json

from app.retrieval.retriever import retrieve


EVAL_FILE = "data/evaluation/retrieval_eval.json"


async def evaluate():
    with open(EVAL_FILE, "r", encoding="utf-8") as file:
        test_cases = json.load(file)

    passed = 0

    reciprocal_rank_sum = 0.0
    chunk_queries = 0

    hit_at_3 = 0
    hit_queries = 0

    no_answer_correct = 0
    no_answer_queries = 0

    for test_case in test_cases:
        question = test_case["question"]
        expected_document = test_case["expected_document"]

        relevant_chunks = set(test_case.get("relevant_chunks", []))

        results = await retrieve(question)

        retrieved_documents = {
            result["document_id"]
            for result in results
        }

        print(f"\nQuestion: {question}")

        for rank, result in enumerate(results, start=1):
            print(
                f"  Rank: {rank} | "
                f"Document: {result['document_id']} | "
                f"Chunk: {result['chunk_id']} | "
                f"Distance: {result['distance']:.4f}"
            )

        # Document-level accuracy
        if expected_document is None:
            success = len(results) == 0

            no_answer_queries += 1

            if success:
                no_answer_correct += 1

        else:
            success = expected_document in retrieved_documents

        if success:
            passed += 1

        # Chunk-level evaluation
        if relevant_chunks:
            chunk_queries += 1
            hit_queries += 1

            relevant_rank = next(
                (
                    rank
                    for rank, result in enumerate(results, start=1)
                    if (
                        result["document_id"] == expected_document
                        and result["chunk_id"] in relevant_chunks
                    )
                ),
                None,
            )

            if relevant_rank is not None:
                reciprocal_rank_sum += 1 / relevant_rank

            top_3_relevant = any(
                result["document_id"] == expected_document
                and result["chunk_id"] in relevant_chunks
                for result in results[:3]
            )

            if top_3_relevant:
                hit_at_3 += 1

        status = "PASS" if success else "FAIL"

        print(f"\n[{status}] {question}")
        print(f"Expected document: {expected_document}")
        print(f"Retrieved documents: {sorted(retrieved_documents)}")

        if relevant_chunks:
            print(f"Expected relevant chunks: {sorted(relevant_chunks)}")
            print(
                f"First relevant chunk rank: "
                f"{relevant_rank if relevant_rank is not None else 'Not found'}"
            )

    total = len(test_cases)

    print("\n------------------------------")
    print(f"Document-level accuracy: {passed}/{total} ({passed / total:.2%})")

    if chunk_queries:
        mrr = reciprocal_rank_sum / chunk_queries
        print(f"Chunk-level MRR: {mrr:.3f}")
    else:
        print("Chunk-level MRR: N/A")

    if hit_queries:
        hit_rate_at_3 = hit_at_3 / hit_queries
        print(f"Chunk-level Hit Rate@3: {hit_rate_at_3:.3f}")
    else:
        print("Chunk-level Hit Rate@3: N/A")

    if no_answer_queries:
        no_answer_accuracy = no_answer_correct / no_answer_queries
        print(
            f"No-answer accuracy: "
            f"{no_answer_correct}/{no_answer_queries} "
            f"({no_answer_accuracy:.2%})"
        )
    else:
        print("No-answer accuracy: N/A")


if __name__ == "__main__":
    asyncio.run(evaluate())
