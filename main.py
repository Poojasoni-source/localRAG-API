import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from ingest import build_index
from retriever import search_index

app = FastAPI(title="Local Context-Aware RAG API")


class QueryRequest(BaseModel):
    question: str
    top_k: int = 3


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    temp_path = "temp_upload.pdf"
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        num_chunks = build_index(temp_path)
        return {
            "filename": file.filename,
            "chunks_indexed": num_chunks,
            "message": "PDF indexed successfully.",
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/query")
def query_document(payload: QueryRequest):
    try:
        results = search_index(payload.question, top_k=payload.top_k)
        return {
            "question": payload.question,
            "top_matches": results,
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))