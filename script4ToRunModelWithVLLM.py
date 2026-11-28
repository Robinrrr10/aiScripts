import os
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_TARGET_DEVICE"] = "cpu"
os.environ["VLLM_CPU_KVCACHE_SPACE"] = "2"

from vllm import LLM

llm = LLM(model="models/Qwen_Qwen2.5-0.5B-Instruct", enforce_eager=True)
result = llm.chat([{"role": "user", "content": "What is python?"}])
print("Output:", result[0].outputs[0].text)