"""
Open-Source ChatModel via Local Hugging Face Pipeline (Local Execution)
- Downloads model weights & tokenizer onto your machine for 100% offline/private inference.
- Hardware note: Runs on GPU if CUDA is available, otherwise falls back to CPU/RAM.
"""
import os 
import torch 
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

# Optional: Redirect Hugging Face model cache away from C: drive if disk space is limited
# WSL path to your Windows D: drive
os.environ["HF_HOME"] = "/mnt/d/huggingface_cache" 

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA GPU was not detected. Start this from your Ubuntu GPU environment."
    )

print("Using GPU:", torch.cuda.get_device_name(0))

# 1. Download and initialize the local text-generation pipeline
LLM = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    task = 'text-generation',
    device = 0,  # GPU device index (0 for the first GPU),
    model_kwargs={
        "torch_dtype": torch.float16,
    },
    pipeline_kwargs={
        'temperature' : 0.5,
        "max_new_tokens" : 150, 
        "do_sample": True
    }
)         


# 2. Wrap in ChatHuggingFace for consistent `.invoke()` and `.content` interface
model = ChatHuggingFace(llm=LLM) 

results = model.invoke("What is the capital of India? Answer in one sentence")

print(results.content)