from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import time

model_id = "models/Qwen_Qwen2.5-0.5B-Instruct"

start_time = time.time()
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", torch_dtype="auto")
load_time = time.time() - start_time
print(f"Model loading time: {load_time} seconds")

prompt = "What is if __init__ in python?"
messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)

start_time = time.time()
outputs = model.generate(**inputs, max_new_tokens=200, do_sample=False)
gen_time = time.time() - start_time
print(f"Generation time: {gen_time} seconds")

input_token_count = inputs["input_ids"].shape[1]
output_token_count = outputs.shape[1] - input_token_count
answer = tokenizer.decode(outputs[0][input_token_count:], skip_special_tokens=True)

print("\n=======Answer========")
print(answer)

print("\n=======Details (Normal Trasformer) ========")
print("Device            : ", model.device)
print("Model load time   : ", round(load_time, 2), "seconds")
print("Input tokens      : ", input_token_count)
print("Output tokens     : ", output_token_count)
print("Generation time   : ", round(gen_time, 2), "seconds")
print("Token per sec     : ", round(output_token_count / gen_time, 2))
print("\n======================")


print("\n======= MULTI LOAD (10 requests, one by one) ========")
total_load_time = 0
total_tokens = 0
start_time = time.time()
for i in range(10):
    q = [{"role": "user", "content": "Give me one fun fact number " + str(i + 1)}]
    t = tokenizer.apply_chat_template(q, tokenize=False, add_generation_prompt=True)
    inp = tokenizer(t, return_tensors="pt").to(model.device)
    out = model.generate(**inp, max_new_tokens=100, do_sample=False)
    print(f"Request {i + 1} completed.")
    total_tokens += out.shape[1] - inp["input_ids"].shape[1]
total_time = time.time() - start_time

print("\n=======Details (MULTI LOAD) ========")
print("Device                    : ", model.device)
print("Total time for 10 requests: ", round(total_time, 2), "seconds")
print("Total tokens generated    : ", total_tokens)
print("Token per sec             : ", round(total_tokens / total_time, 2))
print("\n======================")