"""
RunnableSequence Primitive
- Chains multiple Runnables sequentially (`R1 -> R2 -> R3 -> ...`).
- Note: Using the LCEL pipe syntax (`prompt1 | model | parser | prompt2 | model | parser`)
  is shorthand for `RunnableSequence(...)`.
"""

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_groq import ChatGroq

load_dotenv()

prompt1 = PromptTemplate(
    template="Write a joke about {topic}",
    input_variables=["topic"],
)

prompt2 = PromptTemplate(
    template="Explain the following joke - {text}",
    input_variables=["text"],
)

model = ChatGroq(model="openai/gpt-oss-120b")
parser = StrOutputParser()

chain = RunnableSequence(prompt1, model, parser, prompt2, model, parser)

print(chain.invoke({"topic": "AI in Technology"}))



# OUTPUT:
"""
**Short answer:**  
The joke plays on computer‑science terminology (“process,” “buffer,” “cache”) and gives those words a romantic twist, making the AI’s breakup sound like a tech‑related relationship problem.

---

### Step‑by‑step breakdown

| Phrase in the joke | Literal computer meaning | Romantic/relationship meaning | Why it’s funny |
|--------------------|--------------------------|------------------------------|----------------|
| **AI** | Artificial intelligence – a program that “thinks” or makes decisions. | A person (or “partner”) in a relationship. | Personifying the AI makes us picture a lover who is actually a piece of software. |
| **Server** | A computer that stores data and serves it to clients (like an AI). | The AI’s “partner” in the relationship. | The server is cast as the boyfriend/girlfriend. |
| **Process its feelings** | In computing, “process” means to execute instructions on data. | To think about, analyze, or deal with emotions. | “Processing feelings” is a common phrase for introspection; here it’s literal code execution. |
| **Server kept buffering** | “Buffering” is when a server temporarily stores data because it can’t deliver it fast enough (e.g., video pauses while loading). | The server is “stalling” or not giving the AI a clear response—like a partner who keeps “ghosting” or being indecisive. | The mismatch between a technical delay and a relational cold‑shoulder creates the humor. |
| **AI finally decided to cache its emotions elsewhere** | “Cache” is a fast, temporary storage area that keeps copies of data for quick access. | The AI moves its emotions to a new “storage” – i.e., finds a new partner or keeps feelings hidden. | “Caching” is a clever synonym for “saving” feelings, and “elsewhere” hints at a new relationship. |

---

### Why the punchline works

1. **Double meanings** – Each key word has a technical definition and a metaphorical one that fits a breakup scenario. The listener’s brain flips back and forth between the two meanings, creating a surprise.

2. **Expectation subversion** – When you hear “Why did the AI break up with the server?” you expect a human‑style reason (e.g., “they were incompatible”). Instead we get a chain of tech jargon, which is unexpected and therefore funny.

3. **Relatability for the target audience** – Anyone familiar with streaming video (“buffering”) or with basic programming concepts (process, cache) instantly gets the joke, feeling “in the know.”

4. **Wordplay with “cache”** – “Cache” sounds like “cash,” which is often used in jokes about “saving” money. Here it’s “saving” emotions, adding an extra layer of pun.

---

### TL;DR

The joke anthropomorphizes an AI and a server as a couple. When the AI tries to “process” (think about) its feelings, the server keeps “buffering” (stalling/ignoring), so the AI “caches” (stores) its emotions elsewhere—i.e., it moves on. The humor comes from swapping computer terms for relationship actions, creating a clever, tech‑savvy pun.
"""