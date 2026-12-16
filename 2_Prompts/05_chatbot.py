"""
Stateful Terminal Chatbot
- Preserves multi-turn context by appending HumanMessage and AIMessage objects
  to `chat_history` on every turn.
"""
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
 

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b") 

# Initialize conversation history with a system instruction
chat_history = [
    SystemMessage(content="You are a helpful AI assistant.")
]
print("Chatbot started. Type 'exit' to quit.\n")

while True: 
    user_input = input("You: ")
    if user_input.strip().lower() == "exit":
        print("Exiting chatbot. Sayonara!")
        break

    # Record the user's message with explicit HumanMessage role 
    chat_history.append(HumanMessage(content=user_input))

    # Pass the full history so the model retains prior context
    result = model.invoke(chat_history)

    # Record assistant reply with explicit AIMessage role
    chat_history.append(AIMessage(content=result.content))
    print(f"AI: {result.content}\n")

print("\nSession History:")
print(chat_history)