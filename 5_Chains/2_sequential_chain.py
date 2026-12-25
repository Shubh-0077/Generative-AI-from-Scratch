"""
Sequential LCEL Chain
- Chains two LLM calls sequentially:
  1. Generates a detailed report on a topic.
  2. Feeds the parsed report into a second prompt to extract a 5-point summary.
"""

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

load_dotenv()

prompt1 = PromptTemplate(
    template="Generate a detailed report on {topic}",
    input_variables=["topic"],
)

prompt2 = PromptTemplate(
    template="Generate a 5 pointer summary from the following text\n{text}",
    input_variables=["text"],
)

model = ChatGroq(model="openai/gpt-oss-120b")
parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

result = chain.invoke({"topic": "High salaries roles in Indian IT & Finance sectors in 2026-27"})
print(result)

print("\n--- Chain Graph ---")
chain.get_graph().print_ascii()



# OUTPUT:
"""
**5‑point summary**

1. **Top‑earning roles (FY 2026‑27)** – In Indian IT, the highest‑paid positions are Chief AI Officer (₹55‑85 LPA), Enterprise Cloud Architect (Multi‑Cloud) and C‑level Cyber‑Security roles (₹45‑70 LPA). In Finance, the top brackets belong to Head of Digital & AI Transformation (₹50‑80 LPA) and Chief Risk & Compliance Officer (₹45‑70 LPA).  

2. **Key salary drivers** – Rapid adoption of generative AI, multi‑cloud migration, stricter data‑privacy (DPDP 2024) and AI‑governance push IT salaries up; in finance, AI‑driven underwriting, RegTech (Basel‑III‑India, DPDP), embedded‑finance platforms and ESG mandates drive compensation.  

3. **Market backdrop** – IT services revenue is projected to hit ₹14.7 trn (+9.7 % YoY) with AI‑related services rising 50 % and cloud services 37 % YoY. Finance assets grow 6 % while fintech transaction volume jumps 22 %; AI‑based credit scoring adoption climbs from 30 % to 55 %.  

4. **Methodology** – Salary figures combine five sources (NASSCOM, AIMA, Mercer, H1BData India, and confidential company data) covering > 30 k professionals; salaries are inflation‑adjusted (CPI 5.3 %) and represent the median of the top 10 % earners (≥ ₹30 LPA).  

5. **Emerging high‑pay niches** – Both sectors see new premium roles such as Quantum Computing Engineer, AI‑Ethics Lead, Metaverse Experience Designer, AI‑Driven Credit‑Risk Model Auditor, DeFi Compliance Lead, and Sustainable Finance Product Engineer, with compensation typically ranging from ₹30‑55 LPA.

--- Chain Graph ---
     +-------------+       
     | PromptInput |       
     +-------------+       
            *              
            *              
            *              
    +----------------+     
    | PromptTemplate |     
    +----------------+     
            *              
            *              
            *              
      +----------+         
      | ChatGroq |         
      +----------+         
            *              
            *              
            *              
   +-----------------+     
   | StrOutputParser |     
   +-----------------+     
            *              
            *              
            *              
+-----------------------+  
| StrOutputParserOutput |  
+-----------------------+  
            *              
            *              
            *              
    +----------------+     
    | PromptTemplate |     
    +----------------+     
            *              
            *              
            *              
      +----------+         
      | ChatGroq |         
      +----------+         
            *              
            *              
            *              
   +-----------------+     
   | StrOutputParser |     
   +-----------------+     
            *              
            *              
            *              
+-----------------------+  
| StrOutputParserOutput |  
+-----------------------+  
"""