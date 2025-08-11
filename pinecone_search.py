from pinecone import Pinecone
import os
from dotenv import load_dotenv
load_dotenv()

api_key = os.getenv("PINECONE_API_KEY")
host = os.getenv("PINECONE_HOST")

pc = Pinecone(api_key=api_key)
index = pc.Index(host=host)

# You need to convert your query text into an embedding vector first:
# query_text = "Disease prevention"

results = index.search(
    namespace="__default__", 
    query={
        "inputs": {"text": "Disease prevention"}, 
        "top_k": 2
    },
    fields=["category", "text"]
)

print(results)