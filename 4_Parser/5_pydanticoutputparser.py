"""
PydanticOutputParser
- Combines strict schema enforcement with runtime type validation and constraints.
- Returns an instance of the `Person` Pydantic BaseModel.
"""

from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b")


class Person(BaseModel):
    name: str = Field(description="Name of the person")
    age: int = Field(gt=18, description="Age of the person")
    city: str = Field(description="Name of the city the person belongs to")


parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template="Generate the name, age and city of a fictional {place} person\n{format_instruction}",
    input_variables=["place"],
    partial_variables={"format_instruction": parser.get_format_instructions()},
)

chain = template | model | parser

final_result = chain.invoke({"place": "Japanese"})

print("Result Type:", type(final_result))
print("Full Object:", final_result)
print("Name:", final_result.name, "| Age:", final_result.age, "| City:", final_result.city)




# OUTPUT
"""
Result Type: <class '__main__.Person'>
Full Object: name='Haruki Tanaka' age=27 city='Osaka'
Name: Haruki Tanaka | Age: 27 | City: Osaka
"""