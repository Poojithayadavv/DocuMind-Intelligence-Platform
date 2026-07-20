from celery import Celery
import os, sys, time, json, pickle
sys.path.append("/app/shared")

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
celery_app = Celery("documind", broker=REDIS_URL, backend=REDIS_URL)

STORE_DIR = "/tmp/docstore"

@celery_app.task(name="process_document")
def process_document(doc_id: str, text: str):
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        import google.generativeai as genai
        import numpy as np

        os.makedirs(STORE_DIR, exist_ok=True)
        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500, chunk_overlap=100,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_text(text)
        print(f"[Worker] doc_id={doc_id}: split into {len(chunks)} chunks")

        embeddings = []
        for i, chunk in enumerate(chunks):
            result = genai.embed_content(
                model="models/gemini-embedding-001",
                content=chunk,
            )
            embeddings.append(result["embedding"])
            if (i + 1) % 80 == 0:
                print(f"[Worker] Rate limit pause...")
                time.sleep(62)

        store = {"chunks": chunks, "embeddings": embeddings}
        with open(f"{STORE_DIR}/{doc_id}.pkl", "wb") as f:
            pickle.dump(store, f)

        print(f"[Worker] doc_id={doc_id}: stored {len(chunks)} vectors")
        return {"status": "completed", "chunks": len(chunks)}
    except Exception as e:
        print(f"[Worker] ERROR for doc_id={doc_id}: {e}")
        raise
