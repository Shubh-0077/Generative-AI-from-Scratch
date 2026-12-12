# Closed-Source ChatModel: Anthropic (Claude)
from langchain_google_genai import ChatGoogleGenerativeAI 
from dotenv import load_dotenv

# loads GOOGLE_API_KEY from .env
load_dotenv()
model = ChatGoogleGenerativeAI(
    model="gemini-1.5-pro",
    temperature=0.3,
)

result = model.invoke('What is the capital of India?')

print("Content:", result.content)
