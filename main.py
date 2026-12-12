from ibm_watsonx_ai import APIClient
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from dotenv import load_dotenv
load_dotenv()
import os

api_url=os.getenv("PROJCET_URL")
ibm_api_key=os.getenv("IBM_API_KEY")
projcetid=os.getenv("PROJCET_ID")
if not api_url:
    raise ValueError("WATSONX_URL is missing in .env")

if not ibm_api_key:
    raise ValueError("WATSONX_APIKEY is missing in .env")

if not projcetid:
    raise ValueError("WATSONX_PROJECT_ID is missing in .env")

credentials = Credentials(
   url = api_url,
   api_key = ibm_api_key,
)
client = APIClient(credentials)

model = ModelInference(
model_id="mistralai/mistral-small-3-1-24b-instruct-2503",
api_client=client,
project_id=projcetid,
params = {
      "max_new_tokens": 100
}
)
prompt = 'How far is Paris from Bangalore?'
#print(model.generate(prompt))
#print(model.generate_text(prompt))
result=client.foundation_models.TextModels.show()
print(result)

