from langgraph.graph import MessagesState
from langchain.chat_models import init_chat_model
from main import retrieve_tool
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage
from prompts import GENERATE_ANSWER_PROMPT, GRADE_PROMPT, REWRITE_PROMPT

response_model = init_chat_model(
    "openrouter:liquid/lfm-3-1.7b:free", max_tokens=1024
)


def generate_query_or_respond(state: MessagesState):
    response = response_model.bind_tools([retrieve_tool]).invoke(state["messages"])
    return {"messages": [response]}


class GradeDocuments(BaseModel):

    binary_score: str = Field(description="Respond with a 'yes' if relevant, else 'no'")


grade_model = init_chat_model(
    "openrouter:liquid/lfm-3-1.7b:free", max_tokens=1024
)


def grade_documents(state: MessagesState):
    question = state["messages"][0].content
    context = state["messages"][-1].content

    prompt = GRADE_PROMPT.format(question=question, context=context)
    response = grade_model.with_structured_output(GradeDocuments).invoke(
        [HumanMessage(content=prompt)]
    )
    if response.binary_score == "yes":
        return "generate_answer"
    return "rewrite_question"


def rewrite_question(state: MessagesState):
    question = state["messages"][0].content

    prompt = REWRITE_PROMPT.format(question)
    response = response_model.invoke([HumanMessage(content=prompt)])
    return {"messages": [HumanMessage(content=response.content)]}


def generate_answer(state: MessagesState):
    question = state["messages"][0].content
    context = state["messages"][-1].content

    prompt = GENERATE_ANSWER_PROMPT.format(question=question, context=context)
    response = response_model.invoke([HumanMessage(content=prompt)])
    return {"messages": [response]}
