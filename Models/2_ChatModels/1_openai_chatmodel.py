# Closed-Source ChatModel: OpenAI
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

# Key hyperparameters:
# - temperature (0.0 to 2.0): 0.0-0.3 = deterministic/factual; 1.0-1.5+ = creative/random
# - max_completion_tokens: caps output length to control latency and API token cost
model = ChatOpenAI(
    model="gpt-4",
    temperature=0.2,
    max_completion_tokens=100
)

result = model.invoke('What is the capital of India?')

# Inspect full AIMessage metadata (tokens, finish_reason, model_name)
print("Full AIMessage:", result)
print("-" * 50)


# Extract only the text response
print("Content:", result.content)
