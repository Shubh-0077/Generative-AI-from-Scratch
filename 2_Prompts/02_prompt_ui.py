"""
Streamlit Research Summarizer UI
- Loads a pre-built JSON prompt template.
- Chains the template directly into ChatOpenAI using LCEL (`template | model`).
""" 

from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts.loading import load_prompt
from langchain_groq import ChatGroq

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
)

# Find template.json beside this Python file
template_path = Path(__file__).with_name("template.json")
template = load_prompt(str(template_path))

st.header("Research Paper Summarizer")

paper_input = st.selectbox(
    "Select Research Paper",
    [
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "GPT-3: Language Models are Few-Shot Learners",
        "Diffusion Models Beat GANs on Image Synthesis",
    ],
)

style_input = st.selectbox(
    "Select Summary Style",
    ["Beginner-Friendly", "Technical", "Code-Oriented"],
)

length_input = st.selectbox(
    "Select Explanation Length",
    [
        "Short (1–2 paragraphs)",
        "Medium (3–5 paragraphs)",
        "Long (detailed breakdown)",
    ],
)

if st.button("Generate Summary"):
    chain = template | model

    with st.spinner("Generating summary..."):
        try:
            response = chain.invoke(
                {
                    "paper_input": paper_input,
                    "style_input": style_input,
                    "length_input": length_input,
                }
            )

            st.write(response.content)

        except Exception as error:
            st.error(f"Could not generate the summary: {error}")