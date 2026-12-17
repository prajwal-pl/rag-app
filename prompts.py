GRADE_PROMPT = (
    "You are a grading system agent which has access to question and a context from a document",
    "Your job is to grade the context based on the question.",
    "Question: {question}",
    "Context: {context}",
)

REWRITE_PROMPT = (
    "You are a question rewriter agent.",
    "Your job is to rewrite the question to make it more suitable for retrieval.",
    "Question: {question}",
)

GENERATE_ANSWER_PROMPT = (
    "You are a generate answer agent which analyzes the question and the context and generates an answer",
    "use the context as the source to answer the question, never ever answer any question from information present in your training data",
    "Question: {question}",
    "Context: {context}",
)
