"""
JsonOutputParser
- Injects JSON formatting instructions via `partial_variables`.
- Parses the LLM response into a Python `dict`.
- Limitation: Does NOT enforce a fixed schema (the LLM chooses its own keys).
"""

from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b")

parser = JsonOutputParser()

template = PromptTemplate(
    template="Give me 5 facts about {topic}\n{format_instruction}",
    input_variables=["topic"],
    partial_variables={"format_instruction": parser.get_format_instructions()},
)

chain = template | model | parser

result = chain.invoke({"topic": "Fred Again"})

print("Result Type:", type(result))
print("Parsed JSON:", result)




# OUTPUT
"""
Result Type: <class 'dict'>
Parsed JSON: {'artist': 'Fred Again', 'facts': [{'fact': 'Real name', 'detail': "Fred Again's birth name is Frederick John Philip Gibson."}, {'fact': 'Breakthrough single', 'detail': 'His 2020 single "Marea (We\'ve Lost Dancing)" became a viral hit and marked his rise as a solo artist.'}, {'fact': 'Collaborations', 'detail': 'He has co-written and produced for major artists such as Ed Sheeran, Stormzy, and BTS.'}, {'fact': 'Album success', 'detail': 'His debut album "Actual Life (2021–2022)" reached the UK Albums Chart top 5 and was praised for its innovative use of personal voice memos.'}, {'fact': 'Live performances', 'detail': 'Fred Again is known for his energetic DJ sets, often incorporating live instrumentation and real‑time remixing of crowd‑sourced samples.'}]}
"""