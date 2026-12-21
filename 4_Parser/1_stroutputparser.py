"""
Multi-Step Prompting WITHOUT StrOutputParser
- Requires manually extracting `.content` between every model invocation.
- Works with both Hugging Face open-source models and OpenAI models.
"""

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import ChatHuggingFace
from langchain_huggingface import ChatHuggingFace
from langchain_groq import ChatGroq

load_dotenv()

model = ChatGroq( model="openai/gpt-oss-120b")

# 1st prompt: Detailed report
template1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=["topic"],
)

# 2nd prompt: 5-line summary
template2 = PromptTemplate(
    template="Write a 5 line summary on the following text.\n{text}",
    input_variables=["text"],
)

prompt1 = template1.invoke({"topic": "AI in Education"})
result1 = model.invoke(prompt1)

prompt2 = template2.invoke({"text": result1.content})
result2 = model.invoke(prompt2)

print(result2.content)




# OUTPUT 
"""
- AI is rapidly transforming K‑12, higher education, and lifelong‑learning, with adaptive learning in 38 % of US public schools and recommendation engines in 55 % of colleges, projected to add US $150 bn to the global education market by 2030 (CAGR 18 %). 

- Core applications include personalised learning, intelligent tutoring/assessment, administrative chat‑bots, generative content creation, and predictive analytics—each delivering gains in engagement, scalability, cost‑efficiency, and dropout reduction.  

- Major risks involve algorithmic bias, data‑privacy violations, hallucinated content, over‑reliance on automation, and inequitable access, demanding robust governance, bias audits, and human‑in‑the‑loop controls.

- Real‑world pilots (e.g., LAUSD’s adaptive math, University of Edinburgh’s ChatGPT‑4‑Turbo TA, Accenture’s generative‑AI micro‑learning) show measurable improvements in test scores, feedback speed, and learner engagement while highlighting the need for teacher training.  

- Recommended actions: enact tiered AI risk frameworks and data‑governance laws, invest in equitable infrastructure, embed AI‑ethics committees and continuous educator upskilling, and require vendors to provide transparent, explainable, and bias‑tested solutions.
"""