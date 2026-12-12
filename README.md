<div align="center">

# Generative AI with LangChain

**A diagram-first learning journey: from the Gen AI roadmap and LangChain basics to RAG, AI agents and local LLMs.**

![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat&logo=langchain&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=flat&logo=ollama&logoColor=white)
![Progress](https://img.shields.io/badge/Progress-5%2F21-4DD0E1?style=flat)
![Status](https://img.shields.io/badge/Status-In%20Progress-F5A623?style=flat)

[Progress](#progress) · [Curriculum](#curriculum) · [Projects](#projects) · [Tech Stack](#tech-stack) · [Setup](#setup) 

</div>

---

## About

This repository documents my journey into Generative AI. Each lecture has its own notes and notebooks, written for fast revision: short theory, clean code and diagrams over long paragraphs.

It continues my earlier work: [Deep Learning](<https://github.com/Shubh-0077/Deep-Learning-from-Scratch>) (Theory & Keras notebooks) and my [PyTorch](https://github.com/Shubh-0077/PyTorch-for-Deep-Learning) revision notes.

---

## Progress

| Section | Lectures | Status |
| :--- | :---: | :---: |
| Generative AI Fundamentals | 1–2 | ✅ |
| LangChain Fundamentals | 3–5 | 🚧 |
| Prompts & Output Handling | 6–8 | ⬜ |
| Chains & Runnables | 9–11 | ⬜ |
| Document Processing & Retrieval | 12–15 | ⬜ |
| Retrieval-Augmented Generation (RAG) | 16–17 | ⬜ |
| AI Agents & Tool Integration | 18–20 | ⬜ |
| Local LLMs | 21 | ⬜ |

✅ done · 🚧 in progress · ⬜ pending

---

## Learning Path

```mermaid
flowchart LR
    A[Gen AI Fundamentals] --> B[LangChain Fundamentals]
    B --> C[Prompts & Output Handling]
    C --> D[Chains & Runnables]
    D --> E[Document Processing & Retrieval]
    E --> F[RAG]
    F --> G[AI Agents & Tools]
    G --> H[Local LLMs]
```

---

## Curriculum

### 1. Generative AI Fundamentals

| Topic / Concept | Status |
| :--- | :---: |
| **1. Generative AI Roadmap**: what Gen AI is, learning path, key building blocks | ✅ |
| **2. Introduction to Generative AI with LangChain**: why LangChain, LLM apps overview | ✅ |

### 2. LangChain Fundamentals

| Topic / Concept | Status |
| :--- | :---: |
| **3. Introduction to LangChain**: framework overview, installation, first LLM call | ⬜ |
| **4. Core Components of LangChain**: models, prompts, chains, memory, indexes, agents | ⬜ |
| **5. LangChain Models**: LLMs vs chat models, embedding models, provider integrations | ⬜ |

### 3. Prompts & Output Handling

| Topic / Concept | Status |
| :--- | :---: |
| **6. Prompt Engineering with LangChain**: `PromptTemplate`, `ChatPromptTemplate`, `MessagesPlaceholder` | ⬜ |
| **7. Structured Output in LangChain**: `with_structured_output`, `TypedDict`, Pydantic, JSON schema | ⬜ |
| **8. Output Parsers in LangChain**: `StrOutputParser`, `JsonOutputParser`, `PydanticOutputParser` | ⬜ |

### 4. Chains & Runnables

| Topic / Concept | Status |
| :--- | :---: |
| **9. Chains in LangChain**: simple, sequential, parallel, conditional chains | ⬜ |
| **10. LangChain Runnables – Part 1**: Runnable interface, task-specific and primitive runnables | ⬜ |
| **11. LangChain Runnables – Part 2**: `RunnableSequence`, `RunnableParallel`, `RunnablePassthrough`, `RunnableLambda`, `RunnableBranch` | ⬜ |

### 5. Document Processing & Retrieval

| Topic / Concept | Status |
| :--- | :---: |
| **12. Document Loaders in LangChain**: text, PDF, web and directory loaders | ⬜ |
| **13. Text Splitters in LangChain**: chunking strategies, chunk size and overlap | ⬜ |
| **14. Vector Stores in LangChain**: embeddings, similarity search, Chroma / FAISS | ⬜ |
| **15. Retrievers in LangChain**: vector store retriever, MMR, multi-query, contextual compression | ⬜ |

### 6. Retrieval-Augmented Generation (RAG)

| Topic / Concept | Status |
| :--- | :---: |
| **16. Retrieval-Augmented Generation (RAG)**: indexing, retrieval, augmentation, generation | ⬜ |
| **17. Building a YouTube RAG Chatbot using LangChain**: transcript ingestion, chunking, retrieval, Q&A chain | ⬜ |

```mermaid
flowchart LR
    D[Documents] --> S[Split into chunks]
    S --> E[Embed]
    E --> V[(Vector store)]
    Q[User question] --> R[Retriever]
    V --> R
    R --> P[Prompt + context]
    P --> L[LLM]
    L --> A[Answer]
```

### 7. AI Agents & Tool Integration

| Topic / Concept | Status |
| :--- | :---: |
| **18. Tools in LangChain**: built-in tools, custom tools, `@tool`, toolkits | ⬜ |
| **19. Tool Calling in LangChain**: `bind_tools`, tool messages, tool execution loop | ⬜ |
| **20. Building an End-to-End AI Agent using LangChain**: reasoning, tool use, agent executor | ⬜ |

### 8. Local LLMs

| Topic / Concept | Status |
| :--- | :---: |
| **21. Ollama**: local LLM deployment, model management, using local models in LangChain | ⬜ |

---

## Projects

| Project | Lecture | Stack | Status |
| :--- | :---: | :--- | :---: |
| YouTube RAG Chatbot | 17 | LangChain, embeddings, vector store, retriever | ⬜ |
| End-to-End AI Agent | 20 | LangChain, tools, tool calling | ⬜ |

---

## Tech Stack

| Area | Tools |
| :--- | :--- |
| Language | Python |
| Framework | LangChain |
| Models | OpenAI, Google Gemini, Hugging Face, Ollama (local) |
| Retrieval | Chroma / FAISS, embeddings |
| Environment | Jupyter Notebook, `python-dotenv` |

---

## Repository Structure

```text
.
├── Models/
├── 02_langchain_fundamentals/
├── 03_prompts_and_output_handling/
├── 04_chains_and_runnables/
├── 05_document_processing_and_retrieval/
├── 06_rag/
├── 07_agents_and_tools/
├── 08_local_llms/
├── assets/
└── README.md
```

---

## Setup

```bash
git clone https://github.com/Shubh-0077/<your-genai-repo>.git
cd <your-genai-repo>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project root (never commit it):

```env
OPENAI_API_KEY=your_key_here
GOOGLE_API_KEY=your_key_here
GROQ_API_KEY=your_key_here
HUGGINGFACEHUB_API_TOKEN=your_key_here
```

For local models (lecture 21), install [Ollama](https://ollama.com) and pull a model, for example `ollama pull llama3.2`.

---

<div align="center">

Built while learning in public. If this helps you, consider giving it a ⭐

[GitHub](https://github.com/Shubh-0077) · [Back to top](#generative-ai-with-langchain)

</div>
