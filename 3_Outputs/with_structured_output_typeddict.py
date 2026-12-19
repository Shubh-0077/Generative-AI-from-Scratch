"""
Structured Output using TypedDict
- Uses `Annotated[type, "description"]` to instruct the LLM on what to extract.
- Uses `Optional` and `Literal` to constrain choices and handle missing fields.
- Returns a standard Python `dict`.
"""

from typing import Annotated, Literal, Optional, TypedDict
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b")


# Define the structured output schema using TypedDict
class Review(TypedDict):
    key_themes: Annotated[
        list[str],
        "Write down all the key themes discussed in the review in a list",
    ]
    summary: Annotated[str, "A brief summary of the review"]
    sentiment: Annotated[
        Literal["pos", "neg"],
        "Return sentiment of the review either negative or positive",
    ]
    pros: Annotated[
        Optional[list[str]],
        "Write down all the pros inside a list",
    ]
    cons: Annotated[
        Optional[list[str]],
        "Write down all the cons inside a list",
    ]
    name: Annotated[
        Optional[str],
        "Write the name of the reviewer",
    ]


# Bind the schema to the chat model
structured_model = model.with_structured_output(Review)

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
print("Sentiment:", result["sentiment"])
print("Reviewer:", result.get("name"))



# OUTPUT 
"""
Result Type: <class 'dict'>
Full Output: {'cons': ['Phone is quite bulky and heavy for one-handed use', 'Price tag is steep'], 'key_themes': ['Performance', 'Battery Life', 'Charging Speed', 'Ergonomics', 'Price'], 'name': 'Shubham Malkar', 'pros': ['Snapdragon 8 Gen 3 processor handles heavy multitasking and gaming effortlessly', '5000mAh battery easily lasts a full day', '45W fast charging'], 'sentiment': 'pos', 'summary': 'The Samsung Galaxy S24 Ultra offers powerful performance and strong battery life with fast charging, but its bulkiness and high price are notable drawbacks.'}
Sentiment: pos
Reviewer: Shubham Malkar
"""