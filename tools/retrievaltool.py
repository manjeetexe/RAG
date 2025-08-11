from langchain.tools import tool
from pinecone import Pinecone
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("PINECONE_API_KEY")
host = os.getenv("PINECONE_HOST")

pc = Pinecone(api_key=api_key)
index = pc.Index(host=host)

@tool
def pinecone_search(query: str) -> str:
    """
    Search Pinecone vector DB for relevant Techfest info given a text query.
    Returns matching chunks as a string.
    """
    results = index.search(
        namespace="__default__",
        query={
            "inputs": {"text": query},
            "top_k": 2
        },
        fields=["category", "text"]
    )
    print(results)
    return str(results)