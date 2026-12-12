from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from rag_indexing import rag_indexing
app = FastAPI()

@app.post("/upload")
def upload(file: UploadFile = File(...), user_id: str = Form(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    try:
        return rag_indexing(file.file.read(), file.filename, user_id)
    except Exception as e:
        raise HTTPException(500, str(e))