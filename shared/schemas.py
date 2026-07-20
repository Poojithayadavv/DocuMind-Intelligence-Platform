from pydantic import BaseModel
from typing import Optional, List
from enum import Enum

class JobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

class IngestResponse(BaseModel):
    job_id: str
    doc_id: str
    status: JobStatus
    message: str
    filename: str

class AskRequest(BaseModel):
    doc_id: str
    question: str

class SourceChunk(BaseModel):
    text: str
    chunk_index: int

class AskResponse(BaseModel):
    doc_id: str
    question: str
    answer: str
    sources: List[SourceChunk]

class SummaryRequest(BaseModel):
    doc_id: str
    mode: str = "short"   # "short" or "detailed"

class SummaryResponse(BaseModel):
    doc_id: str
    mode: str
    summary: str

class InsightsRequest(BaseModel):
    doc_id: str

class InsightsResponse(BaseModel):
    doc_id: str
    keywords: List[str]
    entities: List[str]
    topics: List[str]
    sentiment: str
    sentiment_score: float