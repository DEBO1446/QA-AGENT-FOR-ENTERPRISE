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
dummy_query = "Who is steve roger is "

dummy_context = {
    "info": "data retrieved",
    "details": [
        {
            "score": 0.82,
            "page": 2,
            "filename": "marvel_character_introduction.pdf",
            "doc_id": "test-doc-1",
            "text": (
                "IRON MAN. Real name: Tony Stark. A billionaire inventor and "
                "genius engineer who built a powered armor suit after being "
                "captured. The suit provides flight, repulsor blasts, and "
                "enhanced strength. He is a founding member of the Avengers."
            ),
        },
        {
            "score": 0.74,
            "page": 3,
            "filename": "marvel_character_introduction.pdf",
            "doc_id": "test-doc-1",
            "text": (
                "CAPTAIN AMERICA. Real name: Steve Rogers. A soldier enhanced "
                "by the Super-Soldier Serum. He carries a vibranium shield and "
                "is known for leadership and tactical skill."
            ),
        },
        {
            "score": 0.61,
            "page": 2,
            "filename": "marvel_character_introduction.pdf",
            "doc_id": "test-doc-1",
            "text": (
                "Stark's armor is powered by an arc reactor. Later versions of "
                "the suit add an AI assistant that helps with navigation and "
                "targeting."
            ),
        },
    ],
}
try:
  responses=llm_summarization(dummy_context,dummy_query)
  print(responses)

except Exception as e:
   print(e)
