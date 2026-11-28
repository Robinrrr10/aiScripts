import os
from vllm import LLM

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
#os.environ["VLLM_TARGET_DEVICE"] = "cpu"
#os.environ["VLLM_CPU_KVCACHE_SPACE"] = "2"

model_path = "models/Qwen_Qwen2.5-0.5B-Instruct"   # model needs to be available in the local path, or you can use a Hugging Face model ID if you have access to it.
llm = LLM(model=model_path, enforce_eager=True)

prompt = "What is python?"
result = llm.chat([{"role": "user", "content": prompt}])

print("Output:", result[0].outputs[0].text)