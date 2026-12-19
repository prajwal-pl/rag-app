from fastapi import APIRouter, File, UploadFile, HTTPException
from graph.graph import graph
from tools import index_pdf
from starlette.concurrency import run_in_threadpool
from langchain_core.messages import HumanMessage
from typing import Annotated

router = APIRouter(prefix="/rag", tags=["rag"])

# @router.get("/")
# async def


@router.post("/upload", status_code=201)
async def upload_file(files: Annotated[list[UploadFile], File()]):
    results = []
    for file in files:
        try:
            if not (file.filename or "").lower().endswith(".pdf"):
                raise HTTPException(
                    status_code=415, detail="file extension must be pdf"
                )

            await file.seek(0)

            result = await run_in_threadpool(index_pdf, file.file, file.filename or "")
            results.append(result)
        finally:
            await file.close()

    return {"documents": results}


@router.post("/query", status_code=200)
def post_query(query: str):
    graph_response = graph.invoke({"messages": [HumanMessage(content=query)]})
    if graph_response.get("messages"):
        return graph_response["messages"][-1].content
    return graph_response
