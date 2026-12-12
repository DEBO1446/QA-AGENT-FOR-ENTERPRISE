from http import client
from dotenv import load_dotenv
import os
load_dotenv()
from pymilvus import MilvusClient

url = os.getenv("ZILLIZ_URI")
token = os.getenv("V_KEY")
apikey=os.getenv("ZILI_KEY")
if not url :
    raise ValueError("url not extracted from env")
if not apikey:
    raise ValueError("api key is not avaliable")

def Vector_Db()->None:
      clients = MilvusClient(
    uri=url,
    token=apikey,
    db_name="default",
    timeout=10,
)
      collections = clients.list_collections()
      print(collections)

Vector_Db()