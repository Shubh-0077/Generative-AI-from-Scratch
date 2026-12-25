"""
Simple LCEL Chain
- Connects a PromptTemplate, ChatOpenAI model, and StrOutputParser using `|`.
- Visualizes the execution graph using `get_graph().print_ascii()`.
"""
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser 

load_dotenv()

prompt = PromptTemplate(
    template="Generate 5 interesting facts about {topic}",
    input_variables=['topic']
)

model = ChatGroq(model="openai/gpt-oss-120b")

parser = StrOutputParser() 

chain = prompt | model | parser 

result = chain.invoke({'topic':'football'})

print(result)

print("\n --- Chain Graph --- \n")
chain.get_graph().print_ascii()


# OUTPUT:
"""
**5 Interesting Facts About Football (Soccer)**  

1. **The World’s First International Match**  
   - The inaugural official international fixture took place on 30 November 1872 between **Scotland and England** in Glasgow. The game ended in a 0‑0 draw and was watched by just 4,000 spectators—tiny compared with today’s multi‑million‑viewer World Cup finals.

2. **A Ball’s Evolution: From Pig’s Bladder to High‑Tech**  
   - Early footballs were literally **inflated pig bladders** stitched into leather. Modern balls (e.g., the Adidas Telstar 18) contain **thermoplastic polyurethane panels, a seamless surface, and a pressure‑sensing chip** that transmits real‑time data on speed, spin, and trajectory.

3. **The “Hand of God” Was Not the First Controversial Handball**  
   - While Diego Maradona’s 1986 “Hand of God” goal is iconic, the **first major handball controversy in a World Cup** occurred in 1966 when **Geoff Hurst’s goal in the England‑West Germany final** was later debated (the ball hit the cross‑bar, bounced down, and may have struck Hurst’s hand before crossing the line).

4. **The Fastest Red Card in History**  
   - In a 2009 match in the **English Premier League**, **Keith Gillespie** was sent off just **12 seconds** after kickoff for a reckless challenge—making it the quickest dismissal on record in top‑flight football.

5. **A Global Language: The “Football” Lexicon**  
   - Over **200 languages** have a distinct word for the sport (e.g., *fútbol*, *fußball*, *football*, *soccer*, *futebol*). UNESCO even classifies football as a **“cultural heritage of humanity,”** recognizing its power to bridge cultures, economies, and politics worldwide.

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
"""