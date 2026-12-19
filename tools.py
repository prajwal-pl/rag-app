import os
import requests
import bs4
from pypdf import PdfReader
from uuid import uuid4
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain.tools import tool
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore, PineconeEmbeddings
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY or not OPENROUTER_API_KEY.strip():
    raise ValueError("Set OPENROUTER_API_KEY in your .env file or environment.")

response_model = init_chat_model("openrouter:liquid/lfm-3-1.7b:free", max_tokens=1024)


def index_pdf(file_obj, filename: str):
    document_id = str(uuid4())
    reader = PdfReader(file_obj)

    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append(
                Document(
                    page_content=text,
                    metadata={
                        "document_id": document_id,
                        "filename": filename,
                        "page": page_number,
                    },
                )
            )

    if not pages:
        raise ValueError("No valid text found in the PDF. The file may require OCR.")

    chunks = text_splitter.split_documents(pages)

    ids = [f"{document_id}: {index}" for index in range(len(chunks))]

    vector_store.add_documents(documents=chunks, ids=ids)

    return {"document_id": document_id, "filename": filename, "chunks": chunks}


text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

pinecone_embeddings = PineconeEmbeddings(model="multilingual-e5-large")

vector_store = PineconeVectorStore(
    index_name="rag-vectors", embedding=pinecone_embeddings
)


def _get_retriever():
    return vector_store.as_retriever(search_kwargs={"k": 4})


@tool
def retrieve_blog_posts(query: str):
    """
    Search for blogs using query, and return information
    about them.
    """
    retriever = _get_retriever()
    retrieved_docs = retriever.invoke(query)
    return "\n\n".join([doc.page_content for doc in retrieved_docs])


retrieve_tool = retrieve_blog_posts

# if __name__ == "__main__":
#     vector = pinecone_embeddings.embed_query("hello world")
#     print(len(vector))
