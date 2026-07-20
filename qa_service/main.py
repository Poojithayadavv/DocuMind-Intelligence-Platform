from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import os, sys, pickle
sys.path.append("/app/shared")
from schemas import AskRequest, AskResponse, SourceChunk
import google.generativeai as genai
import numpy as np

app = FastAPI(title="DocuMind RAG Q&A Service")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])

STORE_DIR = "/tmp/docstore"

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

@app.get("/health")
async def health():
    return {"status": "ok", "service": "qa"}

@app.post("/ask")
async def ask_question(req: AskRequest):
    try:
        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
        store_path = f"{STORE_DIR}/{req.doc_id}.pkl"
        if not os.path.exists(store_path):
            raise HTTPException(status_code=404, detail=f"Document {req.doc_id} not found. Wait 30 seconds after uploading.")

        with open(store_path, "rb") as f:
            store = pickle.load(f)

        q_result = genai.embed_content(model="models/gemini-embedding-001", content=req.question)
        q_embedding = q_result["embedding"]

        scores = [cosine_similarity(q_embedding, e) for e in store["embeddings"]]
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]
        top_chunks = [store["chunks"][i] for i in top_indices]

        context = "\n\n---\n\n".join(top_chunks)
        prompt = f"""Answer the question using ONLY the context below.
If not found, say "I could not find this in the document."

CONTEXT:
{context}

QUESTION: {req.question}

ANSWER:"""

        model = genai.GenerativeModel("gemini-1.5-flash-latest")
        response = model.generate_content(prompt)

        sources = [SourceChunk(text=c[:200], chunk_index=i) for i, c in enumerate(top_chunks)]
        return AskResponse(doc_id=req.doc_id, question=req.question, answer=response.text, sources=sources)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
