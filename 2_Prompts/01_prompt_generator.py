"""
Generates and serializes a reusable PromptTemplate to JSON.
Run this script once to create `template.json` before launching `prompt_ui.py`.
"""

from langchain_core.prompts import PromptTemplate 

# Define a structured prompt with runtime placeholders and validation enabled
prompt_template = PromptTemplate(
    template=(
    "Summarize the research paper '{paper_input}' using a {style_input} approach at a {length_input} length.\n\n"
        "Guidelines:\n"
        "1. Include key equations and intuitive code examples where relevant.\n"
        "2. Use relatable analogies to clarify abstract concepts.\n"
        "3. If specific details are unavailable, state 'Insufficient information available' "
        "rather than guessing.\n"
        "4. Keep the tone clear and aligned with the requested style."
    ), 
    input_variables=["paper_input", "style_input", "length_input"],
    validate_template=True  ## Raises an error immediately if placeholders mismatch input_variables
)


# Persist the template to disk so multiple modules or UI pages can reuse it
prompt_template.save("template.json")
print("Saved template.json successfully")