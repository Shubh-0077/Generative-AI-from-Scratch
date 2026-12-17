"""
ChatPromptTemplate for Dynamic Multi-Turn Prompts
- Uses `(role, template_string)` tuples so placeholders inside both system
  and human messages populate cleanly at runtime.
"""

from langchain_core.prompts import ChatPromptTemplate

# Use role tuples ("system", ...) and ("human", ...) for dynamic variable interpolation
chat_template = ChatPromptTemplate(
    [
        ("system", "You are a knowledgeable {domain} specialist."),
        ("human", "Explain the concept of {topic} in simple terms."),
    ]
)

formatted_prompt = chat_template.invoke(
    {
        "domain": "machine learning",
        "topic": "gradient descent",
    }
)

print(formatted_prompt)