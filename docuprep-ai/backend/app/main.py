import os
import uuid
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.models.schemas import (
    ChatRequest,
    QuizAttemptRequest,
    QuizRequest,
    QuizResponse,
)
from app.services.llm_service import generate_quiz_questions, stream_rag_answer
from app.services.pdf_parser import extract_pages_from_pdf
from app.services.vector_store import build_and_save_index, search_index
from app.services.db import (
    get_document_history,
    list_documents,
    save_document_meta,
    save_quiz_attempt,
)

load_dotenv()

app = FastAPI(
    title="DocuPrep AI API",
    description="RAG-powered study and mock-interview backend",
    version="1.0.0",
)

frontend_url = os.getenv("FRONTEND_URL", "http://localhost:3000")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[frontend_url],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "docuprep-ai-backend"}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_bytes = await file.read()
    pages = extract_pages_from_pdf(file_bytes)
    if not pages:
        raise HTTPException(status_code=400, detail="Could not extract text from PDF.")

    doc_id = uuid.uuid4().hex[:12]
    total_chunks = build_and_save_index(doc_id, pages)
    doc_meta = await save_document_meta(doc_id, file.filename, len(pages), total_chunks)

    return doc_meta


@app.get("/search")
async def search_document(
    doc_id: str = Query(...),
    q: str = Query(...),
    top_k: int = Query(4, ge=1, le=10),
):
    try:
        matches = search_index(doc_id, q, top_k=top_k)
        return {"doc_id": doc_id, "query": q, "matches": matches}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Document index not found.")


@app.post("/chat")
async def chat_with_document(req: ChatRequest):
    try:
        return StreamingResponse(
            stream_rag_answer(req.doc_id, req.question, top_k=req.top_k),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Document index not found.")


@app.post("/generate-quiz", response_model=QuizResponse)
async def create_quiz(req: QuizRequest):
    try:
        questions = await generate_quiz_questions(
            req.doc_id, topic=req.topic, num_questions=req.num_questions
        )
        return QuizResponse(doc_id=req.doc_id, questions=questions)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Document index not found.")

@app.get("/documents")
async def get_documents():
    return {"documents": await list_documents()}


@app.get("/documents/{doc_id}/history")
async def get_history(doc_id: str):
    return await get_document_history(doc_id)


@app.post("/quiz-attempts")
async def record_quiz_attempt(req: QuizAttemptRequest):
    return await save_quiz_attempt(req.doc_id, req.topic, req.score, req.total)