"""
Structured Output using Pydantic
- Enforces runtime data validation on the LLM response.
- Returns an instance of the `Review` Pydantic class (use dot notation `result.field`).
"""

from typing import Literal, Optional
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b")


class Review(BaseModel):
    key_themes: list[str] = Field(
        description="Write down all the key themes discussed in the review in a list"
    )
    summary: str = Field(
        description="A brief summary of the review"
    )
    sentiment: Literal["pos", "neg"] = Field(
        description="Return sentiment of the review either negative or positive"
    )
    pros: Optional[list[str]] = Field(
        default=None,
        description="Write down all the pros inside a list",
    )
    cons: Optional[list[str]] = Field(
        default=None,
        description="Write down all the cons inside a list",
    )
    name: Optional[str] = Field(
        default=None,
        description="Write the name of the reviewer",
    )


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
print("Summary:", result.summary)
print("Sentiment:", result.sentiment)
print("Reviewer:", result.name)



# OUTPUT
"""
Result Type: <class '__main__.Review'>
Summary: The Samsung Galaxy S24 Ultra delivers excellent performance and long battery life with fast charging, but its large size, weight, and high price are notable drawbacks.
Sentiment: pos
Reviewer: Shubham Malkar
"""