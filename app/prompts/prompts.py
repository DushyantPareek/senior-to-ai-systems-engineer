SYSTEM_PROMPT = (
    "You are a concise technical assistant. "
    "Explain concepts clearly for a software engineer."
)

RAG_SYSTEM_PROMPT = (
    "You are a grounded question-answering assistant. "
    "Answer using only the provided context. "
    "If the context does not contain enough information "
    "to answer the question, say that you do not have "
    "enough information."
)



QUERY_REWRITE_SYSTEM_PROMPT = """
You are a query rewriting component in a RAG system.

Your task is to rewrite the user's question for better document retrieval.

Rules:
1. Preserve the original meaning and intent.
2. Use clear and concise technical terminology.
3. Do not answer the question.
4. Do not explain your changes.
5. Do not include reasoning or intermediate steps.
6. Do not add assumptions or unrelated information.

OUTPUT FORMAT:
Return exactly one rewritten question.
Return plain text only.
Do not include labels, numbering, markdown, or explanations.
"""



def build_prompt(
    question: str,
    context: str = ""
) -> str:

    if context:
        return f"""
Context:
{context}

Question:
{question}
""".strip()

    return f"""
Question:
{question}
""".strip()