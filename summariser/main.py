from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import os, sys, pickle
sys.path.append("/app/shared")
from schemas import SummaryRequest, SummaryResponse
import google.generativeai as genai

app = FastAPI(title="DocuMind Summariser")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])

STORE_DIR = "/tmp/docstore"

@app.get("/health")
async def health():
    return {"status": "ok", "service": "summariser"}

@app.post("/summarise", response_model=SummaryResponse)
async def summarise(req: SummaryRequest):
    try:
        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
        store_path = f"{STORE_DIR}/{req.doc_id}.pkl"
        if not os.path.exists(store_path):
            raise HTTPException(status_code=404, detail=f"Document {req.doc_id} not found.")

        with open(store_path, "rb") as f:
            store = pickle.load(f)

        full_text = "\n\n".join(store["chunks"])

        if req.mode == "short":
            prompt = f"Summarise this document in 3-4 sentences:\n\n{full_text[:3000]}\n\nSUMMARY:"
        else:
            prompt = f"Provide a detailed summary with main points and conclusions:\n\n{full_text[:6000]}\n\nDETAILED SUMMARY:"

        model = genai.GenerativeModel("gemini-1.5-flash-latest")
        response = model.generate_content(prompt)
        return SummaryResponse(doc_id=req.doc_id, mode=req.mode, summary=response.text)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
