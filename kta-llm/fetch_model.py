import os
from huggingface_hub import hf_hub_download

REPO_ID = os.getenv("HF_MODEL_REPO", "krmtaa1/kta-qwen3-4b-gguf")
FILENAME = os.getenv("HF_MODEL_FILE", "kta-qwen3-4b-Q4_K_M.gguf")
TARGET_DIR = os.getenv("MODEL_DIR", "/models")

os.makedirs(TARGET_DIR, exist_ok=True)
print(f"[KTA-AI] Fine-tuned GGUF indiriliyor: {REPO_ID} -> {FILENAME}")
saved_path = hf_hub_download(
    repo_id=REPO_ID,
    filename=FILENAME,
    local_dir=TARGET_DIR,
)
print(f"[KTA-AI] Model hazir: {saved_path}")
