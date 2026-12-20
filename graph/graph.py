from .nodes import *
from langgraph.graph import START, END, StateGraph
from langgraph.prebuilt import ToolNode
from tools import retrieve_tool
from langchain_core.messages import HumanMessage

workflow = StateGraph(MessagesState)

workflow.add_node(generate_query_or_respond)
workflow.add_node("retrieve", ToolNode([retrieve_tool]))
workflow.add_node(rewrite_question)
workflow.add_node(generate_answer)

workflow.add_edge(START, "generate_query_or_respond")


def route_on_calls(state: MessagesState):
    last_message = state["messages"][-1]

    if getattr(last_message, "tool_calls", None):
        return "tools"
    return END


workflow.add_conditional_edges(
    "generate_query_or_respond", route_on_calls, {"tools": "retrieve", END: END}
)

workflow.add_conditional_edges("retrieve", grade_documents)

workflow.add_edge("generate_answer", END)
workflow.add_edge("rewrite_question", "generate_query_or_respond")

graph = workflow.compile()


message = graph.invoke(
    {
        "messages": [
            HumanMessage(
                content="how can you use the new knowledge from psycho cybernetics?"
            )
        ]
    }
)

print(message)
