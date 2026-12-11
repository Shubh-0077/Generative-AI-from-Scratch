from dotenv import load_dotenv
from langchain_openai import OpenAI

# Load OPENAI_API_KEY from .env into environment variables
load_dotenv()

# Initialize legacy completion model
llm = OpenAI(model="gpt-3.5-turbo-instruct")

# .invoke() sends a plain string and returns a plain string
result = llm.invoke("What is the capital of India?")

print(result)