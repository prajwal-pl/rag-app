from fastapi import APIRouter
from graph.graph import graph
from langchain_core.messages import HumanMessage

router = APIRouter(prefix="/rag", tags=["rag"])

# @router.get("/")
# async def


@router.post("/query", status_code=200)
def post_query(query: str):
    graph_response = graph.invoke({"messages": [HumanMessage(content=query)]})
    if graph_response.get("messages"):
        return graph_response["messages"][-1].content
    return graph_response
