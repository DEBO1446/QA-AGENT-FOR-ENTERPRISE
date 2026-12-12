from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from RAG_PIPEPLINE.rag_indexing import rag_indexing
from RAG_PIPEPLINE.rag_retrival import Retrive
app = FastAPI()

@app.post("/uploaddocument")
def upload(file: UploadFile = File(...), user_id: str = Form(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    try:
        return rag_indexing(file.file.read(), file.filename, user_id)
    except Exception as e:
        raise HTTPException(500, str(e))
@app.post("/query")
def User_Query(Query:str,userid:str):

    try:
     return  Retrive(Query,userid)
    except Exception:
        return str(Exception)
