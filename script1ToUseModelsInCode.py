from huggingface_hub import snapshot_download
from transformers import pipeline


model_id = "Qwen/Qwen2.5-1.5B-Instruct"
model_path = "models/" + model_id.replace("/", "_")

# print(f"Downloading model {model_id} to {model_path}")
# snapshot_download(repo_id=model_id, local_dir=model_path)
# print(f"Model downloaded to {model_path}")

classifier = pipeline("sentiment-analysis")
print(classifier("Trying to use model in code"))

generator = pipeline("text-generation", model=model_path)
result = generator("Explain what is java in one sentence.", max_new_tokens=50)
print(result[0]["generated_text"])