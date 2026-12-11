from typing import Optional
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    doc_id: str
    question: str = Field(..., min_length=2)
    top_k: int = Field(4, ge=1, le=10)


class QuizRequest(BaseModel):
    doc_id: str
    topic: Optional[str] = None
    num_questions: int = Field(5, ge=1, le=10)


class QuizQuestion(BaseModel):
    question: str
    options: list[str]
    correct_answer: str
    explanation: str
    page: int


class QuizResponse(BaseModel):
    doc_id: str
    questions: list[QuizQuestion]

class QuizAttemptRequest(BaseModel):
    doc_id: str
    topic: Optional[str] = None
    score: int = Field(..., ge=0)
    total: int = Field(..., ge=1)