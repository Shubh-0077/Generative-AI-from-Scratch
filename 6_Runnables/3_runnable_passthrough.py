"""
RunnablePassthrough Primitive
- Passes the incoming input forward completely unchanged.
- Paired with `RunnableParallel` here so the final output retains BOTH the generated
  joke AND its downstream explanation.
"""

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableSequence,
)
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

joke_gen_chain = RunnableSequence(prompt1, model, parser)

parallel_chain = RunnableParallel(
    {
        "joke": RunnablePassthrough(),
        "explanation": RunnableSequence(prompt2, model, parser),
    }
)

final_chain = RunnableSequence(joke_gen_chain, parallel_chain)

result = final_chain.invoke({"topic": "football"})
print("Joke:\n", result["joke"])
print("\nExplanation:\n", result["explanation"])



# OUTPUT:
"""
Joke:
 Why did the football team go to the bank?

Because they wanted to get their **quarter‑back**!

Explanation:
 **The joke**

> *Why did the football team go to the bank?*  
> *Because they wanted to get their **quarter‑back**!*

**Why it’s funny – the mechanics of the wordplay**

1. **Two meanings of “quarter”**  
   * In everyday language a **quarter** is a 25‑cent coin, which you can obtain at a bank (or a store, a vending machine, etc.).  
   * In American football a **quarter** is also one of the four time periods that make up a game.

2. **The term “quarterback”**  
   * In football, the **quarterback** (often abbreviated “QB”) is the player who receives the ball from the center and leads the offense.  
   * If you split the word into its literal parts—*quarter* + *back*—it can be read as “the back (i.e., the thing that is behind) a quarter,” i.e., a quarter that you get back from the bank.

3. **The “bank” set‑up**  
   * A bank is a place where you go to **get** (or “withdraw”) money, including quarters.  
   * By saying the team went to the bank *to get their quarter‑back*, the joke pretends the team is looking for a literal coin (“quarter”) that they can “take back” from the bank, while simultaneously invoking the football position.

4. **The surprise (the “punchline”)**  
   * The listener expects an answer related to money (e.g., “to get a loan” or “to cash a check”).  
   * Instead, the answer flips the expectation by using the football term **quarterback**, which sounds like “quarter back” (a quarter you get back). The incongruity between the financial setting and the sports term creates the humor.

**Putting it all together**

- *Setup*: “Why did the football team go to the bank?” – sets up a scenario that naturally involves money.  
- *Punchline*: “Because they wanted to get their quarter‑back!” – uses a **pun** (a play on words) that conflates the financial meaning of “quarter” with the football position “quarterback.” The humor comes from the double meaning and the unexpected twist from a money‑related answer to a sports‑related one.

So the joke works because **“quarter‑back”** can be interpreted both as:

1. **A football player** (the usual meaning), and  
2. **A “quarter” that you get back from the bank** (a literal, money‑related meaning).

The clash of those two contexts—sports vs. banking—creates the comedic surpris
"""