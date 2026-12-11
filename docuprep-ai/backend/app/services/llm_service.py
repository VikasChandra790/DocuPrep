import json
import os
from typing import AsyncGenerator
from groq import AsyncGroq
from app.services.db import save_chat_message

from app.models.schemas import QuizQuestion
from app.services.vector_store import DATA_DIR, search_index

MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


def _get_client() -> AsyncGroq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "your_groq_api_key_here":
        raise RuntimeError("GROQ_API_KEY is not configured in .env")
    return AsyncGroq(api_key=api_key)


async def stream_rag_answer(
    doc_id: str, question: str, top_k: int = 4
) -> AsyncGenerator[str, None]:
    """Retrieves top-k chunks and yields SSE events: sources -> tokens -> done."""
    matches = search_index(doc_id, question, top_k=top_k)

    # 1. Send retrieved page citations first
    sources_payload = [
        {
            "page": m["page"],
            "score": m["score"],
            "snippet": m["text"][:160] + "...",
        }
        for m in matches
    ]
    yield f"data: {json.dumps({'type': 'sources', 'sources': sources_payload})}\n\n"

    context_block = "\n\n".join(
        f"[Page {m['page']}]\n{m['text']}" for m in matches
    )

    system_prompt = (
        "You are DocuPrep AI, a precise technical study assistant. "
        "Answer the user's question using ONLY the provided document excerpts. "
        "Cite page numbers inline like (Page 3). "
        "If the excerpts do not contain the answer, reply: "
        "'I could not find this information in the uploaded document.'"
    )

    user_prompt = f"Document Excerpts:\n{context_block}\n\nQuestion: {question}"

    client = _get_client()
    stream = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        stream=True,
    )

    full_answer = []
    # 2. Stream tokens as they arrive
    async for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            full_answer.append(delta)
            yield f"data: {json.dumps({'type': 'token', 'content': delta})}\n\n"

    # 3. Signal completion and persist to MongoDB
    yield f"data: {json.dumps({'type': 'done'})}\n\n"
    await save_chat_message(
        doc_id=doc_id,
        question=question,
        answer="".join(full_answer),
        sources=sources_payload,
    )


async def generate_quiz_questions(
    doc_id: str, topic: str | None = None, num_questions: int = 5
) -> list[QuizQuestion]:
    """Generates structured JSON multiple-choice questions grounded in the PDF."""
    if topic:
        chunks = search_index(doc_id, topic, top_k=5)
    else:
        chunks_path = DATA_DIR / f"{doc_id}_chunks.json"
        if not chunks_path.exists():
            raise FileNotFoundError(f"Index not found for doc_id={doc_id}")
        with open(chunks_path, "r", encoding="utf-8") as f:
            all_chunks = json.load(f)
        # Sample up to 6 chunks evenly across the document
        step = max(1, len(all_chunks) // 6)
        chunks = all_chunks[::step][:6]

    context_block = "\n\n".join(
        f"[Page {c['page']}]\n{c['text']}" for c in chunks
    )

    system_prompt = (
        "You are a technical interviewer and study coach. "
        "Generate multiple-choice questions strictly from the provided document excerpts. "
        "Return ONLY valid JSON matching this exact structure:\n"
        '{"questions": [{"question": "...", "options": ["A", "B", "C", "D"], '
        '"correct_answer": "exact text of correct option", '
        '"explanation": "short explanation citing the concept", "page": 1}]}'
    )

    user_prompt = (
        f"Create {num_questions} multiple-choice questions"
        f"{f' focused on: {topic}' if topic else ''}.\n\n"
        f"Document Excerpts:\n{context_block}"
    )

    client = _get_client()
    response = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        response_format={"type": "json_object"},
    )

    raw_json = response.choices[0].message.content or "{}"
    parsed = json.loads(raw_json)
    return [QuizQuestion(**q) for q in parsed.get("questions", [])]