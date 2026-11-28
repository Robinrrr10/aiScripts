import os
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

#As we are running on a CPU, we can set the target device to CPU. This will allow vLLM to use the CPU for inference instead of the GPU. If you have a GPU, you can set this to "cuda" or "cuda:0" to use the first GPU.
# For GPU below line was not needed, but for CPU it is needed to set the target device to CPU. This will allow vLLM to use the CPU for inference instead of the GPU. If you have a GPU, you can set this to "cuda" or "cuda:0" to use the first GPU.
os.environ["VLLM_TARGET_DEVICE"] = "cpu"

#Below are opt
os.environ["VLLM_CPU_KVCACHE_SPACE"] = "2"       # Safe for 16 GB host / ~8 GB WSL RAM
os.environ["VLLM_CPU_OMP_THREADS_BIND"] = "0-3"  # 1 thread per physical core (4 cores)

import time
from vllm import LLM, SamplingParams

model_id = "models/Qwen_Qwen2.5-0.5B-Instruct"

start_time = time.perf_counter()
#llm = LLM(model=model_id)
#Commanded above and given below are some opt for CPU usage, memory and threads. The below is the default vLLM loading command.
llm = LLM(
    model=model_id,
    dtype="float32",          # Native AVX2 speed on 4-core CPUs (~2 GB RAM)
    enforce_eager=True,
    max_model_len=2048,       # Prevents oversized 32K context buffer allocation
    max_num_seqs=16,          # Sized for your 10-request batch without extra overhead
)
load_time = time.perf_counter() - start_time
print(f"Model loading time: {load_time} seconds")

# 1. Warmup (triggers one-time Triton CPU kernel compilation)
llm.chat([[{"role": "user", "content": "Hi"}]], SamplingParams(max_tokens=1))

# 2. Single Request Benchmark
settings = SamplingParams(temperature=0.0, max_tokens=200)

prompt = "What is if __init__ in python?"
messages = [{"role": "user", "content": prompt}]
start_time = time.perf_counter()
#result = llm.generate(messages, sampling_params=settings)
#Commanded above and given below are some opt for CPU usage, memory and threads. The below is the default vLLM generation command.
result = llm.chat(messages, sampling_params=settings)
gen_time = time.perf_counter() - start_time
print(f"Generation time: {gen_time} seconds")

input_token_count = len(result[0].prompt_token_ids)
output_token_count = len(result[0].outputs[0].token_ids)

print("\n=======Answer========")
print(result[0].outputs[0].text)

print("\n=======Details (vLLM Single Request) ========")
print("Model load time   : ", round(load_time, 2), "seconds")
print("Input tokens      : ", input_token_count)
print("Output tokens     : ", output_token_count)
print("Generation time   : ", round(gen_time, 2), "seconds")
print("Output tok/sec    : ", round(output_token_count / gen_time, 2))
print("Total tok/sec     : ", round((input_token_count + output_token_count) / gen_time, 2))
print("\n===========================================")

# 3. Multi-Request Batched Benchmark (10 concurrent requests)
print("\n======= MULTI LOAD (10 requests, batched) ========")

settings = SamplingParams(temperature=0.0, max_tokens=100)
all_messages = []
for i in range(10):
    all_messages.append([{"role": "user", "content": "Give me one fun fact number " + str(i + 1)}])

start_time = time.perf_counter()
results = llm.chat(all_messages, settings)
total_time = time.perf_counter() - start_time

total_input_tokens = sum(len(r.prompt_token_ids) for r in results)
total_output_tokens = sum(len(r.outputs[0].token_ids) for r in results)

print("\n=======Details (MULTI LOAD - Batched) ========")
print("Total time for 10 requests: ", round(total_time, 2), "seconds")
print("Total input tokens        : ", total_input_tokens)
print("Total output tokens       : ", total_output_tokens)
print("Output tok/sec (batched)  : ", round(total_output_tokens / total_time, 2))
print("Total tok/sec (batched)   : ", round((total_input_tokens + total_output_tokens) / total_time, 2))
print("\n=============================================")
