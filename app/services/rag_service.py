from app.retrieval.retriever import retrieve
from app.retrieval.indexer import build_index
from app.services.llm_service import (
    ask_llm,
    rewrite_query,
)
from app.prompts.prompts import RAG_SYSTEM_PROMPT

async def ask_with_rag(
    question: str
) -> dict:

    retrieval_question = await rewrite_query(question)

    print(f"[RAG] Original question: {question}")
    print(f"[RAG] Rewritten question: {retrieval_question}")

    results = await retrieve(
        question=retrieval_question
    )

    for result in results:
        print(
            f"Document: {result['document_id']} | "
            f"Chunk: {result['chunk_id']} | "
            f"Distance: {result['distance']:.4f} | "
            f"Text: {result['text']}"
        )

    if not results:
        return {
            "answer": (
                "I couldn't find relevant information "
                "in the available knowledge base."
            ),
            "sources": [],
        }

    context = "\n\n".join(
        (
            f"[Source: {result['source']} | "
            f"Section: {result['section']} | "
            f"Chunk: {result['chunk_id']}]\n"
            f"{result['text']}"
        )
        for result in results
    )

    answer = await ask_llm(
        question=question,
        context=context,
        system_prompt=RAG_SYSTEM_PROMPT
    )

    sources = [
        {
            "document_id": result["document_id"],
            "chunk_id": result["chunk_id"],
            "source": result["source"],
            "section": result["section"],
            "distance": result["distance"],
        }
        for result in results
    ]

    return {
        "answer": answer,
        "sources": sources,
    }

if __name__ == "__main__":
    import asyncio

    async def test():
        await build_index()

        result = await ask_with_rag(
            "What is Kubernetes?"
        )

        print("\n[Answer]")
        print(result["answer"])

        print("\n[Sources]")

        for source in result["sources"]:
            print(
                f"Document: {source['document_id']} | "
                f"Chunk: {source['chunk_id']} | "
                f"{source['source']} | "
                f"{source['section']} | "
                f"Distance: {source['distance']:.4f}"
            )