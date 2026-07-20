from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import os, sys, pickle, json
sys.path.append("/app/shared")
from schemas import InsightsRequest, InsightsResponse
import google.generativeai as genai

app = FastAPI(title="DocuMind Insights")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])

STORE_DIR = "/tmp/docstore"

@app.get("/health")
async def health():
    return {"status": "ok", "service": "insights"}

@app.post("/insights", response_model=InsightsResponse)
async def extract_insights(req: InsightsRequest):
    try:
        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
        store_path = f"{STORE_DIR}/{req.doc_id}.pkl"
        if not os.path.exists(store_path):
            raise HTTPException(status_code=404, detail=f"Document {req.doc_id} not found.")

        with open(store_path, "rb") as f:
            store = pickle.load(f)

        full_text = "\n\n".join(store["chunks"])

        prompt = f"""Analyse this document and return ONLY valid JSON, no other text:
{{
  "keywords": ["word1","word2","word3","word4","word5"],
  "entities": ["entity1","entity2","entity3"],
  "topics": ["topic1","topic2","topic3"],
  "sentiment": "positive",
  "sentiment_score": 0.7
}}

DOCUMENT:
{full_text[:4000]}

JSON:"""

        model = genai.GenerativeModel("gemini-1.5-flash-latest")
        response = model.generate_content(prompt)
        raw = response.text.strip().replace("`json","").replace("`","").strip()
        data = json.loads(raw)

        return InsightsResponse(
            doc_id=req.doc_id,
            keywords=data.get("keywords",[]),
            entities=data.get("entities",[]),
            topics=data.get("topics",[]),
            sentiment=data.get("sentiment","neutral"),
            sentiment_score=float(data.get("sentiment_score",0.5))
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
