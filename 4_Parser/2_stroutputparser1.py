"""
Multi-Step Prompting WITH StrOutputParser
- Strips AIMessage metadata automatically so outputs pipe cleanly into the next prompt.
- Uses an end-to-end LCEL chain: `template1 | model | parser | template2 | model | parser`.
"""

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b")

template1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=["topic"],
)

template2 = PromptTemplate(
    template="Write a 5 line summary on the following text.\n{text}",
    input_variables=["text"],
)

parser = StrOutputParser()

# Single unified pipeline
chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({"topic": "AI in Education"})
print(result)



# OUTPUT
"""
- AI has moved from experimental tools to mainstream education, now powering personalized learning for 300 M+ K‑12 students, intelligent tutoring, and automated assessments with >90 % human‑grade agreement.  

- Current applications span adaptive platforms, ITS, analytics, NLP assistants, and administrative automation, delivering higher engagement, improved outcomes, and operational efficiencies.  

- Major challenges persist: data‑privacy/security, algorithmic bias, teacher workforce impacts, reliability/transparency, and broader ethical‑legal concerns.  

- Global case studies (Finland’s LearnSphere, Stanford’s AI‑Mentor, Germany’s SkillForge, Kenya’s M‑Learn) demonstrate measurable gains in achievement, retention, and equity. 

- The report recommends a human‑in‑the‑loop governance model, standardized data policies, algorithmic audits, teacher upskilling, and open‑source interoperability to guide responsible AI integration.
"""