

from dotenv import load_dotenv
import os
load_dotenv()
from ibm_watsonx_ai import APIClient
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import Embeddings, ModelInference
from pymilvus import MilvusClient
class Notprovided(Exception):
      pass
def allowed_user(userid:str):
   allowed_db={
      os.getenv("USERID1"),
      os.getenv("USERID2"),
      os.getenv("USERID3")
   }
   if userid.strip() not in allowed_db:
      return False
   return True
   
ibm_key=os.getenv("IBM_API_KEY")
projcet_id=os.getenv("PROJCET_ID")
projcet_url=os.getenv("PROJCET_URL")
credentials = Credentials(
           url = projcet_url,
           api_key =ibm_key,
        )
def llm_summarization(context:dict,userquery:str):
     
    try:
     if not context:
        raise  Notprovided("context is not proivded")
     if not userquery:
        raise Notprovided("userquery is not provided")
     client = APIClient(credentials)
     
     params = {
        "time_limit": 10000,
        "max_new_token": 150
     }
     
     model_id = "meta-llama/llama-3-3-70b-instruct"
     project_id = projcet_id
     space_id = None # optional
     verify = False
     
     model = ModelInference(
     model_id=model_id,
     api_client=client,
     params=params,
     project_id=project_id,
     space_id=space_id,
     verify=verify,
     )
     prompt="""
       you are a helpful QA agent your name is zoro
       you help enterprise and normal people to give information and summary
       which help user to answer their query about question
       you analyse the context which is provided to you via
       rag (retrival augment system)
       you provided all details against the user query
       if not find part of the details just say i dont know about the query is not provided in pdf
       and also provide page no if avaliable in the context


"""
     
     messages = [
     {
        "role": "system",
        "content": prompt
       
        
     },
     {
        "role": "user",
        "content": [
           {
           "type": "text",
           "text": f' here is original user query {userquery.strip()} and context provided is {context}'
           }
        ]
     },
     
     ]
     finalresult=model.chat(messages=messages)
     
     return finalresult["choices"][0]["message"]["content"]
    except Exception as e:
        return e





def Retrive(query:str,userid:str):
    try:
        userquery=query.strip()
        if not userquery:
           raise PermissionError("user is not provided Query")
        if not userid:
           raise ValueError("user id is not provided")
        res=allowed_user(userid)
       
        if  res==False:
           raise PermissionError( f"{userid} you are not permitted to acces the chat")
        
        
        
        client = APIClient(credentials)
        embeddinf_model = Embeddings(
        model_id="ibm/slate-30m-english-rtrvr-v2",
        api_client=client,
        project_id=projcet_id,
        )
        model_embeding=embeddinf_model.embed_query(userquery)
        url=os.getenv("ZILLIZ_URI")
        v_key=os.getenv("ZILI_KEY")
        collcetioname=os.getenv("COLLCETION_NAME")
        if not url:
           return "url is not  provided from env"
        if not v_key:
           return "token is not provided from env"
        if not collcetioname:
           return "collcetion name is not provided"
        clients=MilvusClient(
            uri=url,
            token=v_key
        )

        result = clients.search(
        collection_name=collcetioname,
        anns_field="vector",
        data=[model_embeding],
        filter=f'user_id =="{userid}"',
        limit=3,
        search_params={"metric_type": "COSINE"},
        output_fields=["text", "page", "filename", "doc_id"],
    
         )
        
        llm_ouput=llm_summarization(result,userquery)
        return {
           "info":"response generated",
           "llm_summarization":llm_ouput
        }
    except Exception as e:
      return f"{type(e).__name__}: {e}"
