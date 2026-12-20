"""
Structured Output using JSON Schema
- Language-agnostic schema format ideal when sharing contracts across Python, JS, etc.
- Returns a standard Python `dict`.
"""

from dotenv import load_dotenv
from langchain_groq import ChatGroq 

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b")

json_schema = {
    "title": "Review",
    "type": "object",
    "properties": {
        "key_themes": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Write down all the key themes discussed in the review in a list",
        },
        "summary": {
            "type": "string",
            "description": "A brief summary of the review",
        },
        "sentiment": {
            "type": "string",
            "enum": ["pos", "neg"],
            "description": "Return sentiment of the review either negative or positive",
        },
        "pros": {
            "type": ["array", "null"],
            "items": {"type": "string"},
            "description": "Write down all the pros inside a list",
        },
        "cons": {
            "type": ["array", "null"],
            "items": {"type": "string"},
            "description": "Write down all the cons inside a list",
        },
        "name": {
            "type": ["string", "null"],
            "description": "Write the name of the reviewer",
        },
    },
    "required": ["key_themes", "summary", "sentiment"],
}

structured_model = model.with_structured_output(json_schema)

sample_review = """
I recently upgraded to the Samsung Galaxy S24 Ultra, and there is a lot to love here.
The Snapdragon 8 Gen 3 processor handles heavy multitasking and gaming effortlessly,
and the 5000mAh battery easily lasts a full day with 45W fast charging. However,
the phone is quite bulky and heavy for one-handed use, and the price tag is steep.
Review by Shubham Malkar
"""

result = structured_model.invoke(sample_review)

print("Result Type:", type(result))
print("Full Output:", result)
print("Key Themes:", result["key_themes"])




# OUTPUT 
"""
Result Type: <class 'dict'>

Full Output: {'cons': ['Phone is quite bulky and heavy for one-handed use', 'Price tag is steep'], 'key_themes': ['Performance', 'Battery Life', 'Charging Speed', 'Size and Ergonomics', 'Price'], 'name': 'Shubham Malkar', 'pros': ['Snapdragon 8 Gen 3 processor handles heavy multitasking and gaming effortlessly', '5000mAh battery easily lasts a full day', '45W fast charging'], 'sentiment': 'pos', 'summary': "The reviewer loves the Samsung Galaxy S24 Ultra's powerful performance, long battery life, and fast charging, but finds it bulky for one-handed use and considers it expensive."}

Key Themes: ['Performance', 'Battery Life', 'Charging Speed', 'Size and Ergonomics', 'Price']
"""