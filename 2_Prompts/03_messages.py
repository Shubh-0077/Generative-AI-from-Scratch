"""
Demonstrates LangChain's three core message classes:
- SystemMessage: Defines model behavior/persona.
- HumanMessage: Represents user queries.
- AIMessage: Represents assistant replies.
"""

from dotenv import load_dotenv 
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage 
from langchain_groq import ChatGroq 

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b"
)

# Maintain conversation context by storing messages in a list 
conversation = [
    SystemMessage(content="You are a concise, helpful technical tutor."),
    HumanMessage(content="Explain what Machine Learning does in two sentences.")
]

response = model.invoke(conversation)

# wrap the model's response in an AIMessage for consistency 
conversation.append(AIMessage(content=response.content))

for msg in conversation:
    print(f"{msg.__class__.__name__}: {msg.content}\n")