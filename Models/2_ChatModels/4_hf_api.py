from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Loads GROQ_API_KEY from .env
load_dotenv()

# # 1. Groq model
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
)

result = llm.invoke("What is the capital of India?")

print(result.content)