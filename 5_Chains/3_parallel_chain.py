"""
Parallel LCEL Chain
- Uses `RunnableParallel` to execute two branches concurrently on the same input:
  1. Generates concise study notes using OpenAI.
  2. Generates 5 Q&A quiz items using Anthropic Claude.
- Merges both outputs into a single document via a downstream `merge_chain`.
"""

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_groq import ChatGroq

load_dotenv()

model1 = ChatGroq(model="openai/gpt-oss-20b")
model2 = ChatGroq(model="openai/gpt-oss-120b")

prompt1 = PromptTemplate(
    template="Generate short and simple notes from the following text\n{text}",
    input_variables=["text"],
)

prompt2 = PromptTemplate(
    template="Generate 5 short question answers from the following text\n{text}",
    input_variables=["text"],
)

prompt3 = PromptTemplate(
    template="Merge the provided notes and quiz into a single document\nnotes -> {notes} and quiz -> {quiz}",
    input_variables=["notes", "quiz"],
)

parser = StrOutputParser()

parallel_chain = RunnableParallel(
    {
        "notes": prompt1 | model1 | parser,
        "quiz": prompt2 | model2 | parser,
    }
)

merge_chain = prompt3 | model1 | parser

chain = parallel_chain | merge_chain

sample_text = """
Support vector machines (SVMs) are a set of supervised learning methods used for
classification, regression and outliers detection. The advantages of support vector
machines are: Effective in high dimensional spaces. Still effective in cases where
number of dimensions is greater than the number of samples. Uses a subset of training
points in the decision function (called support vectors), so it is also memory efficient.
Versatile: different Kernel functions can be specified for the decision function.
"""

result = chain.invoke({"text": sample_text})
print(result)

print("\n--- Chain Graph ---")
chain.get_graph().print_ascii()



# OUTPUT:
"""
**Support Vector Machines (SVMs): Key Points & Practice Quiz**

---

## 1. Key Points about Support Vector Machines (SVMs)

- **Purpose**  
  - Supervised learning method used for **classification**, **regression**, and **outlier detection**.

- **Strengths**  
  - Excels in **high‑dimensional spaces**; works well when the number of dimensions exceeds the number of samples.  
  - **Memory‑efficient**: only a small subset of the training data (the **support vectors**) is required to define the decision function.

- **Flexibility**  
  - Decision boundaries can be shaped using a variety of **kernel functions** (linear, polynomial, radial basis, etc.), making SVMs adaptable to many problem domains.

---

## 2. Practice Quiz

| # | Question | Answer |
|---|----------|--------|
| **Q1** | What type of learning methods are Support Vector Machines (SVMs)? | **Supervised learning methods**. |
| **Q2** | What tasks can SVMs be used for? | **Classification, regression, and outlier detection**. |
| **Q3** | Why are SVMs effective in high‑dimensional spaces? | They work well even when the number of dimensions exceeds the number of samples. |
| **Q4** | How do SVMs achieve memory efficiency? | They use only a subset of training points—called **support vectors**—in the decision function. |
| **Q5** | What makes SVMs versatile in terms of decision functions? | Different **kernel functions** can be specified for the decision function. |

---

**Tip for Review**:  
- Revisit the key points before attempting the quiz to reinforce understanding.  
- After completing the quiz, compare your answers with the provided solutions to identify any gaps in knowledge.

--- Chain Graph ---
          +---------------------------+            
          | Parallel<notes,quiz>Input |            
          +---------------------------+            
                ***             ***                
              **                   **              
            **                       **            
+----------------+              +----------------+ 
| PromptTemplate |              | PromptTemplate | 
+----------------+              +----------------+ 
          *                             *          
          *                             *          
          *                             *          
    +----------+                  +----------+     
    | ChatGroq |                  | ChatGroq |     
    +----------+                  +----------+     
          *                             *          
          *                             *          
          *                             *          
+-----------------+            +-----------------+ 
| StrOutputParser |            | StrOutputParser | 
+-----------------+            +-----------------+ 
                ***             ***                
                   **         **                   
                     **     **                     
          +----------------------------+           
          | Parallel<notes,quiz>Output |           
          +----------------------------+           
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