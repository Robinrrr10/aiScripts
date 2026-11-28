from huggingface_hub import snapshot_download

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
model_path = "models/" + model_id.replace("/", "_")

print(f"Downloading model {model_id} to {model_path}")
snapshot_download(repo_id=model_id, local_dir=model_path)
print(f"Model downloaded to {model_path}")