"""
RunnableParallel Primitive
- Executes multiple Runnables concurrently on the exact same input.
- Returns a Python dictionary mapping each branch key to its output.
"""

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableSequence
from langchain_groq import ChatGroq

load_dotenv()

prompt1 = PromptTemplate(
    template="Generate a tweet about {topic}",
    input_variables=["topic"],
)

prompt2 = PromptTemplate(
    template="Generate a LinkedIn post about {topic}",
    input_variables=["topic"],
)

model = ChatGroq(model="openai/gpt-oss-120b")
parser = StrOutputParser()

parallel_chain = RunnableParallel(
    {
        "tweet": RunnableSequence(prompt1, model, parser),
        "linkedin": RunnableSequence(prompt2, model, parser),
    }
)

result = parallel_chain.invoke({"topic": "AI"})

print("--- Tweet ---")
print(result["tweet"])
print("\n--- LinkedIn Post ---")
print(result["linkedin"])



# OUTPUT:
"""
--- Tweet ---
🤖✨ AI is turning imagination into reality—one algorithm at a time. From art to medicine, the future feels a little more magical when machines learn to think. #ArtificialIntelligence #FutureTech #Innovation 🚀

--- LinkedIn Post ---
🚀 **Embracing the AI Revolution: Opportunities, Challenges, and the Human Touch** 🚀  

In the past year, we've witnessed AI move from hype to real‑world impact—automating routine tasks, unlocking new insights from data, and even co‑creating content with us. As professionals across industries, here’s what I’m seeing and why it matters to all of us:

1️⃣ **Productivity Boost** – AI assistants are handling scheduling, data cleaning, and preliminary analysis, freeing teams to focus on strategy and creativity.  

2️⃣ **Data‑Driven Decision‑Making** – Predictive models are surfacing trends before they become obvious, helping leaders make smarter, faster choices.  

3️⃣ **Personalized Customer Experiences** – From chatbots that understand nuance to recommendation engines that feel “just right,” AI is raising the bar for service excellence.  

4️⃣ **Ethical Imperatives** – With great power comes great responsibility. Transparency, bias mitigation, and privacy must be baked into every AI rollout.  

5️⃣ **Human‑AI Collaboration** – The most successful projects pair human domain expertise with AI’s speed and pattern‑recognition. It’s not about replacing people; it’s about augmenting us.

💡 **My Takeaway:** The future isn’t “AI vs. Humans”—it’s “AI + Humans.” The organizations that thrive will be those that invest in upskilling, foster cross‑functional AI literacy, and embed ethical guardrails from day one.

🔎 **What’s next for you?**  
- Are you experimenting with AI tools in your workflow?  
- How are you addressing the ethical side of AI in your team?  
- What skills do you think will be most valuable in an AI‑enhanced workplace?

Let’s start a conversation! Share your experiences, lessons learned, or questions in the comments. 👇

#ArtificialIntelligence #AI #MachineLearning #FutureOfWork #DigitalTransformation #EthicalAI #Leadership #Innovation #ContinuousLearning
"""


