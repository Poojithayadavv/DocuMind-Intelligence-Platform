from fastapi import FastAPI, UploadFile, File, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import httpx, os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="DocuMind API Gateway",
    description="Scalable Microservices Architecture for GenAI Workflows",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

INGESTION_URL  = os.getenv("INGESTION_SERVICE_URL", "http://ingestion:8001")
QA_URL         = os.getenv("QA_SERVICE_URL",         "http://qa_service:8002")
SUMMARISER_URL = os.getenv("SUMMARISER_URL",          "http://summariser:8003")
INSIGHTS_URL   = os.getenv("INSIGHTS_URL",            "http://insights:8004")

@app.get("/health")
async def health():
    return {"status": "ok", "service": "gateway", "version": "1.0.0"}

@app.get("/api/v1/status")
async def system_status():
    """Check all downstream services are reachable."""
    statuses = {}
    async with httpx.AsyncClient(timeout=3.0) as client:
        for name, url in [
            ("ingestion", INGESTION_URL),
            ("qa",        QA_URL),
            ("summariser",SUMMARISER_URL),
            ("insights",  INSIGHTS_URL),
        ]:
            try:
                r = await client.get(f"{url}/health")
                statuses[name] = r.json()
            except Exception as e:
                statuses[name] = {"status": "unreachable", "error": str(e)}
    return {"gateway": "online", "services": statuses}

# ── Route: Ingest ──────────────────────────────────────────────────────────────
@app.post("/api/v1/ingest")
async def ingest(file: UploadFile = File(...)):
    async with httpx.AsyncClient(timeout=120.0) as client:
        r = await client.post(
            f"{INGESTION_URL}/ingest",
            files={"file": (file.filename, await file.read(), file.content_type)}
        )
    return r.json()

# ── Route: Ask ─────────────────────────────────────────────────────────────────
@app.post("/api/v1/ask")
async def ask(request: Request):
    body = await request.json()
    async with httpx.AsyncClient(timeout=120.0) as client:
        r = await client.post(f"{QA_URL}/ask", json=body)
    return r.json()

# ── Route: Summarise ───────────────────────────────────────────────────────────
@app.post("/api/v1/summarise")
async def summarise(request: Request):
    body = await request.json()
    async with httpx.AsyncClient(timeout=120.0) as client:
        r = await client.post(f"{SUMMARISER_URL}/summarise", json=body)
    return r.json()

# ── Route: Insights ────────────────────────────────────────────────────────────
@app.post("/api/v1/insights")
async def insights(request: Request):
    body = await request.json()
    async with httpx.AsyncClient(timeout=120.0) as client:
        r = await client.post(f"{INSIGHTS_URL}/insights", json=body)
    return r.json()