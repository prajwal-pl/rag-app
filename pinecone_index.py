import os
import time

from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

load_dotenv()

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index_name = "rag-vectors"

if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=1024,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

deadline = time.monotonic() + 120

while not pc.describe_index(name=index_name).status["ready"]:
    if time.monotonic() > deadline:
        raise TimeoutError("Index is still initializing.")
    time.sleep(5)

print(f"{index_name} is ready")
