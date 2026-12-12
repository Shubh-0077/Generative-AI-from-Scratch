# Closed-Source ChatModel: Anthropic (Claude)
from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

# loads ANTHROPIC_API_KEY from .env
load_dotenv()
model = ChatAnthropic(
    model="claude-3-5-sonnet-20241022",
    temperature=0.3,
    max_completion_tokens=100
)

result = model.invoke('What is the capital of India?')

print("Content:", result.content)
