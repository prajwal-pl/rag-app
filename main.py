from langchain.chat_models import init_chat_model
import bs4
from langchain_core.documents import Document
import requests
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain.tools import tool
import os

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY or not OPENROUTER_API_KEY.strip():
    raise ValueError("Set OPENROUTER_API_KEY in your .env file or environment.")

response_model = init_chat_model(
    "openrouter:liquid/lfm-3-1.7b:free", max_tokens=1024
)

# response_model.


def load_web_page(url: str, bs_kwargs: dict | None = None) -> list[Document]:
    response = requests.get(url, timeout=20)
    response.raise_for_status()
    soup = bs4.BeautifulSoup(response.text, "html.parser", **(bs_kwargs or {}))
    return [Document(page_content=soup.get_text(), metadata={"source": url})]


urls = [
    "https://jalammar.github.io/illustrated-transformer/",
    "https://lilianweng.github.io/",
    "https://huggingface.co/blog",
    "https://huyenchip.com/blog/",
    "https://www.anthropic.com/engineering",
    "https://bair.berkeley.edu/blog/",
    "https://www.anthropic.com/research/building-effective-agents",
]

docs = [load_web_page(url) for url in urls]

# print(docs)

docs_list = [item for sublist in docs for item in sublist]

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

docs_splits = text_splitter.split_documents(docs_list)

# print("Split content", docs_list)

openrouter_embeddings = OpenAIEmbeddings(
    model="nvidia/nemotron-3.5-embed-1b:free",
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
    check_embedding_ctx_length=False,
)


def _get_retriever():
    vectorstore = InMemoryVectorStore.from_documents(
        embedding=openrouter_embeddings, documents=docs_splits
    )
    return vectorstore.as_retriever()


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

print(retrieve_tool.invoke({"query": "how does a transformer work?"}))
