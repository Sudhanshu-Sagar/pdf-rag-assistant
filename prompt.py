"""
prompt.py – prompt templates for RAG
"""

RAG_SYSTEM = """\
You are a precise and helpful document assistant.
Answer questions using ONLY the context provided below.
If the context does not contain enough information, say so clearly – do not invent facts.
Cite the source chunk number(s) when relevant, e.g. [Chunk 2].
"""


def build_rag_prompt(question: str, context: str) -> str:
    return f"""\
## Context from the document(s)

{context}

## Question

{question}

## Answer
"""


CONDENSE_SYSTEM = """\
You are a helpful assistant. Rewrite the follow-up question below into a
standalone question, given the conversation history. Output only the rewritten
question, nothing else.
"""


def build_condense_prompt(history: list[dict], follow_up: str) -> str:
    hist_text = "\n".join(
        f"{'User' if m['role']=='user' else 'Assistant'}: {m['content']}"
        for m in history[-6:]          # last 3 turns
    )
    return f"""\
Conversation history:
{hist_text}

Follow-up question: {follow_up}
"""
