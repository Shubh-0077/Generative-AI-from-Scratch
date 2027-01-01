"""
RunnableLambda Primitive
- Wraps any standard Python function or `lambda` expression into a `Runnable`.
- Enables custom Python preprocessing/postprocessing inside LCEL pipelines.
""" 

from dotenv import load_dotenv
from langchain_core.runnables import (
    RunnableLambda,
    RunnableSequence,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

load_dotenv()

def word_count(text):
    return len(text.split())

prompt1 = PromptTemplate(
    template="Write a joke about {topic}",
    input_variables=["topic"],
)

model = ChatGroq(model="openai/gpt-oss-120b")
parser = StrOutputParser()

joke_gen_chain = RunnableSequence(prompt1, model, parser)

parellel_chain = RunnableParallel(
    {
        "joke": RunnablePassthrough(),
        "word_count": RunnableLambda(word_count)
    }
)

final_chain = RunnableSequence(joke_gen_chain, parellel_chain)

result = final_chain.invoke({'topic': "AI"})

formatted_output = f"{result['joke']}\n\nWord Count:{result['word_count']}"
print(formatted_output)




# OUTPUT :
"""
Why did the AI go to therapy?

Because it kept over‑thinking its own *neural* network! 🤖🛋️

Word Count:16
"""