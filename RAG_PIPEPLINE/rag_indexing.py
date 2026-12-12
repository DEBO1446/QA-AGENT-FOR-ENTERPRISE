from dotenv import load_dotenv
import os
load_dotenv()
from ibm_watsonx_ai import APIClient
from ibm_watsonx_ai import Credentials
#from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.foundation_models import Embeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymilvus import MilvusClient
from .rag_retrival import allowed_user
import json
import os
import uuid
import tempfile
class EnvNotProvided(Exception):
      pass
class FeaturesError(Exception):
     pass

api_url=os.getenv("PROJCET_URL")
ibm_api_key=os.getenv("IBM_API_KEY")
projcetid=os.getenv("PROJCET_ID")
uri = os.getenv("ZILLIZ_URI")
DIM=int(os.getenv("COLLCETION_DIM"))
Collction_name=os.getenv("COLLCETION_NAME")
apikey=os.getenv("ZILI_KEY")
REQUIRED = ["PROJCET_URL", "IBM_API_KEY", "PROJCET_ID",
            "ZILLIZ_URI", "ZILI_KEY", "COLLCETION_NAME", "COLLCETION_DIM"]

missing = [n for n in REQUIRED if not (os.getenv(n) or "").strip()]
if missing:
    raise EnvNotProvided(f"Missing env variables: {', '.join(missing)}")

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




def ensure_collection():
   
         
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
    
    doc_id = str(uuid.uuid4())
    tmp_path = None
    if not allowed_user(user_id):
        raise PermissionError(f'{user_id} your are not allowed')

    try:
        # 1. Save the upload to a temp file (PyPDFLoader needs a path)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        # 2. Extract text page by page, skip empty pages
        pages = PyPDFLoader(tmp_path).load()
        pages = [p for p in pages if p.page_content.strip()]
        if not pages:
            raise FeaturesError("No text found. The PDF may be scanned (needs OCR).")

        # 3. Recursive chunking (each chunk keeps its page metadata)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        chunks = splitter.split_documents(pages)
        texts = [c.page_content.strip() for c in chunks]
       
        
        clients = MilvusClient(
             uri=uri,
             token=apikey
             )
        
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

        
        ensure_collection()
        res=clients.insert(
             collection_name=Collction_name,
             data=rows
        )
        inserted=0
        inserted+=res.get("insert_count", 0)
        return {
            "doc_id": doc_id,
            "filename": filename,
            "pages": len(pages),
            "chunks": len(chunks),
            "inserted": inserted,
            "status":f"upload compeleted of {filename}",
        }
        
    except Exception as e:
        # re-raise so the API can return a proper error
        return {
            "error":e
        }

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)







