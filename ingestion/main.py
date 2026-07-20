from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uuid, os, sys
sys.path.append("/app/shared")
from schemas import IngestResponse, JobStatus
from services.extractor import extract_text

app = FastAPI(title="DocuMind Ingestion Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
async def health():
    return {"status": "ok", "service": "ingestion"}

@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):
    try:
        doc_id = str(uuid.uuid4())[:8]
        job_id = str(uuid.uuid4())[:8]

        contents = await file.read()
        text = extract_text(contents, file.filename)

        if not text.strip():
            raise HTTPException(status_code=400, detail="Could not extract text from file")

        # Queue background processing
        try:
            from workers.tasks import process_document
            process_document.delay(doc_id, text)
        except Exception as e:
            print(f"[Ingestion] Worker queue error: {e}")

        return {
            "job_id": job_id,
            "doc_id": doc_id,
            "status": "processing",
            "message": f"Document received. Processing {len(text)} characters.",
            "filename": file.filename
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))