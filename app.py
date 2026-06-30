from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from search import search
from indexer import build_index
import os
import shutil

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")


class SearchRequest(BaseModel):
    query: str
    k: int = 5


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/pdf/{filename}")
def serve_pdf(filename: str):
    pdf_path = f"pdfs/{filename}"
    if not os.path.exists(pdf_path):
        return {"error": "PDF not found"}
    return FileResponse(pdf_path, media_type="application/pdf")


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        return {"error": "Only PDF files are supported"}

    save_path = f"pdfs/{file.filename}"
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    build_index(pdf_folder="pdfs", data_folder="data", strategy="fixed")

    return {
        "success": True,
        "filename": file.filename,
        "message": f"{file.filename} has been indexed and is ready to search"
    }


@app.post("/search")
def run_search(request: SearchRequest):
    if not request.query.strip():
        return {"results": [], "error": "Query cannot be empty"}

    results = search(query=request.query, k=request.k)

    return {
        "query": request.query,
        "results": results
    }

@app.get("/files")
def list_files():
    """Return list of all indexed PDFs"""
    files = [f for f in os.listdir("pdfs") if f.endswith(".pdf")]
    return {"files": files}


@app.delete("/files/{filename}")
def delete_file(filename: str):
    """Delete a PDF and rebuild the index without it"""
    pdf_path = f"pdfs/{filename}"

    if not os.path.exists(pdf_path):
        return {"error": "File not found"}

    os.remove(pdf_path)
    for f in ["data/index.faiss", "data/chunks.pkl", "data/manifest.json"]:
        if os.path.exists(f):
            os.remove(f)
            
    remaining = [f for f in os.listdir("pdfs") if f.endswith(".pdf")]
    if remaining:
        build_index(pdf_folder="pdfs", data_folder="data", strategy="fixed")

    return {"success": True, "removed": filename}
