"""
StructuredOutputParser
- Enforces exact JSON keys and field descriptions using `ResponseSchema`.
- Imported from `langchain.output_parsers` (not `langchain_core`).
- Limitation: Enforces key structure, but does NOT perform runtime data-type validation.
"""

from dotenv import load_dotenv
from langchain_classic.output_parsers import ResponseSchema, StructuredOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

load_dotenv()


model = ChatGroq(model="openai/gpt-oss-120b")

# Define exact output keys and descriptions
schema = [
    ResponseSchema(name="fact_1", description="Fact 1 about the topic"),
    ResponseSchema(name="fact_2", description="Fact 2 about the topic"),
    ResponseSchema(name="fact_3", description="Fact 3 about the topic"),
]

parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template="Give 3 facts about {topic}\n{format_instruction}",
    input_variables=["topic"],
    partial_variables={"format_instruction": parser.get_format_instructions()},
)

chain = template | model | parser

result = chain.invoke({"topic": "Fred Again"})

print("Result Type:", type(result))
print("Fact 1:", result["fact_1"])
print("Full Output:", result)



# OUTPUT
"""
Result Type: <class 'dict'>
Fact 1: Fred Again (real name: Frederick John Philip Gibson) is a British singer‑songwriter, record producer, and multi‑instrumentalist who rose to prominence through his work with artists like Ed Sheeran, Stormzy, and Clean Bandit.
Full Output: {'fact_1': 'Fred Again (real name: Frederick John Philip Gibson) is a British singer‑songwriter, record producer, and multi‑instrumentalist who rose to prominence through his work with artists like Ed Sheeran, Stormzy, and Clean Bandit.', 'fact_2': 'His debut solo album, *Actual Life (April 14 – December 17 2020)*, was created from samples of his own voice notes, diary entries, and personal recordings, blending electronic production with intimate storytelling.', 'fact_3': 'Fred Again has won multiple awards, including the 2022 Brit Award for British Producer of the Year, and he has been credited with pioneering a new wave of emotionally driven electronic music.'}
"""