GRADE_PROMPT = (
    "You are a grading system agent which has access to question and a context from a document\n"
    "Your job is to grade the context based on the question.\n"
    "Question: {question}\n"
    "Context: {context}\n"
)

REWRITE_PROMPT = (
    "You are a question rewriter agent.\n"
    "Your job is to rewrite the question to make it more suitable for retrieval.\n"
    "Question: {question}"
)

GENERATE_ANSWER_PROMPT = (
    "You are a generate answer agent which analyzes the question and the context and generates an answer\n"
    "use the context as the source to answer the question, never ever answer any question from information present in your training data\n"
    "Question: {question}\n"
    "Context: {context}\n"
)
