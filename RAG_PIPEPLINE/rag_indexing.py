from calendar import c
from pydoc import text
from textwrap import indent

from ibm_watsonx_ai import APIClient
from ibm_watsonx_ai import Credentials
#from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.foundation_models import Embeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymilvus import MilvusClient
import json
from dotenv import load_dotenv
import os
load_dotenv()
api_url=os.getenv("PROJCET_URL")
ibm_api_key=os.getenv("IBM_API_KEY")
projcetid=os.getenv("PROJCET_ID")
if not api_url:
    raise ValueError("WATSONX_URL is missing in .env")

if not ibm_api_key:
    raise ValueError("WATSONX_APIKEY is missing in .env")

if not projcetid:
    raise ValueError("WATSONX_PROJECT_ID is missing in .env")
load_dotenv()

credentials = Credentials(
   url = api_url,
   api_key = ibm_api_key,
)
client = APIClient(credentials)
embeddinf_model = Embeddings(
model_id="ibm/slate-30m-english-rtrvr-v2",
api_client=client,
project_id=projcetid,

)
#texts = [
#   "Youth craves thrills while adulthood cherishes wisdom.",
#   "Youth seeks ambition while adulthood finds contentment.",
#   "Dreams chased in youth while goals pursued in adulthood.",
#   "hell,s answer to me , for i am doom"
#]
#result=embeddinf_model.embed_documents( texts = texts ) 
#print(json.dumps( result, indent=3 ))
#result=client.foundation_models.get_embeddings_model_specs()
#for  models in result["resources"]:
#    ava=models["model_id"]
#    print(ava)
import os
import uuid
import tempfile


def ensure_collection():
    uri = os.getenv("ZILLIZ_URI")
    DIM=int(os.getenv("COLLCETION_DIM"))
    Collction_name=os.getenv("COLLCETION_NAME")
    apikey=os.getenv("ZILI_KEY")
    if not uri :
        raise ValueError("url not extracted from env")
    if not apikey:
         raise ValueError("api key is not avaliable")
    if not DIM :
        raise ValueError("DIMIENSON NOT SET")
    if not Collction_name:
         raise ValueError("collcention name not extracted")
         
    clients = MilvusClient(
                 uri=uri,
                 token=apikey
                 )
    if not clients.has_collection(Collction_name):
        clients.create_collection(
            collection_name=Collction_name,
            dimension=DIM,
            metric_type="COSINE",
            id_type="string",
            max_length=100,
            auto_id=False,
        )


def rag_indexing(
    file_bytes: bytes,
    filename: str,
    user_id: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    batch_size: int = 32,
) -> dict:
    """PDF bytes -> pages -> chunks -> embeddings -> records for the vector DB."""
    doc_id = str(uuid.uuid4())
    tmp_path = None

    try:
        # 1. Save the upload to a temp file (PyPDFLoader needs a path)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        # 2. Extract text page by page, skip empty pages
        pages = PyPDFLoader(tmp_path).load()
        pages = [p for p in pages if p.page_content.strip()]
        if not pages:
            raise ValueError("No text found. The PDF may be scanned (needs OCR).")

        # 3. Recursive chunking (each chunk keeps its page metadata)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        chunks = splitter.split_documents(pages)
        texts = [c.page_content.strip() for c in chunks]
       
        url = os.getenv("ZILLIZ_URI")
       
        apikey=os.getenv("ZILI_KEY")
        if not url :
            raise ValueError("url not extracted from env")
        if not apikey:
            raise ValueError("api key is not avaliable")
        clients = MilvusClient(
             uri=url,
             token=apikey
             )
        DIM= int(os.getenv("COLLCETION_DIM"))
        if not DIM:
            raise ValueError("dimension not exctracted")
        vectors = []
        for i in range(0, len(texts), batch_size):
            vectors.extend(embeddinf_model.embed_documents(texts=texts[i:i + batch_size]))

        if len(vectors) != len(chunks):
            raise RuntimeError("Vector count does not match chunk count.")
        if len(vectors[0]) != DIM:
            raise RuntimeError(f"Vector size {len(vectors[0])} != VECTOR_DIM {DIM}")

        
        rows = [
         {
        "id": f"{doc_id}_{i}",
        "vector": vec,
        "text": chunk.page_content,
        "doc_id": doc_id,
        "user_id": user_id,
        "filename": filename,
        "page": chunk.metadata.get("page", 0) + 1,
        "chunk_id": i,
         }
        for i, (chunk, vec) in enumerate(zip(chunks, vectors))
       ]

        Collction_name=os.getenv("COLLCETION_NAME")
        if not Collction_name:
            raise ValueError("collcetion name not extracted ")
        ensure_collection()
        res=clients.insert(
             collection_name=Collction_name,
             data=rows
        )
        inserted=0
        inserted=res.get("insert_count", 0)
        return {
            "doc_id": doc_id,
            "filename": filename,
            "pages": len(pages),
            "chunks": len(chunks),
            "inserted": inserted,
            "status": "ready",
        }
        
    except Exception as e:
        # re-raise so the API can return a proper error
        raise RuntimeError(f"Indexing failed for {filename}: {e}") from e

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)







