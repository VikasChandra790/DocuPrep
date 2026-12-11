import os
from datetime import datetime, timezone
from dotenv import load_dotenv
from motor.motor_asyncio import AsyncIOMotorClient

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("DB_NAME", "docuprep_ai")

client = AsyncIOMotorClient(MONGODB_URI)
db = client[DB_NAME]

documents_col = db["documents"]
chats_col = db["chat_messages"]
quizzes_col = db["quiz_attempts"]


async def save_document_meta(
    doc_id: str, filename: str, total_pages: int, total_chunks: int
) -> dict:
    doc = {
        "doc_id": doc_id,
        "filename": filename,
        "total_pages": total_pages,
        "total_chunks": total_chunks,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    await documents_col.insert_one({**doc})
    return doc


async def list_documents() -> list[dict]:
    cursor = documents_col.find({}, {"_id": 0}).sort("created_at", -1)
    return await cursor.to_list(length=50)


async def save_chat_message(
    doc_id: str, question: str, answer: str, sources: list[dict]
) -> None:
    await chats_col.insert_one({
        "doc_id": doc_id,
        "question": question,
        "answer": answer,
        "sources": sources,
        "created_at": datetime.now(timezone.utc).isoformat(),
    })


async def get_document_history(doc_id: str) -> dict:
    chats = (
        await chats_col.find({"doc_id": doc_id}, {"_id": 0})
        .sort("created_at", 1)
        .to_list(length=100)
    )
    attempts = (
        await quizzes_col.find({"doc_id": doc_id}, {"_id": 0})
        .sort("created_at", -1)
        .to_list(length=50)
    )
    return {"doc_id": doc_id, "chats": chats, "quiz_attempts": attempts}


async def save_quiz_attempt(
    doc_id: str, topic: str | None, score: int, total: int
) -> dict:
    attempt = {
        "doc_id": doc_id,
        "topic": topic or "General",
        "score": score,
        "total": total,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    await quizzes_col.insert_one({**attempt})
    return attempt