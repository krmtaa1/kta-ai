"""krmtaa1 Hugging Face hesabina kta-qwen3-4b-Q4_K_M.gguf yukleme betigi (yerel HF oturumunu degistirmez)."""

import os
import sys
from huggingface_hub import HfApi

REPO_ID = "krmtaa1/kta-qwen3-4b-gguf"
LOCAL_GGUF = r"C:\Users\Casper\.gemini\antigravity\scratch\kta-ai-weights\kta-qwen3-4b-Q4_K_M.gguf"


def main():
    if not os.path.isfile(LOCAL_GGUF):
        print(f"HATA: GGUF dosyasi bulunamadi: {LOCAL_GGUF}")
        sys.exit(1)

    token = os.getenv("KTA_HF_TOKEN", "").strip()
    if not token:
        token = input("krmtaa1 Hugging Face WRITE token (hf_...): ").strip()
    if not token:
        print("Token bos olamaz!")
        sys.exit(1)

    api = HfApi(token=token)
    me = api.whoami()
    print(f"Giris dogrulandi: {me.get('name')}")
    api.create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True, private=False)
    print(f"Public depo hazir: https://huggingface.co/{REPO_ID}")
    print("kta-qwen3-4b-Q4_K_M.gguf yukleniyor (2.4 GB)...")
    api.upload_file(
        path_or_fileobj=LOCAL_GGUF,
        path_in_repo="kta-qwen3-4b-Q4_K_M.gguf",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Upload QLoRA fine-tuned KTA AI Qwen3-4B Q4_K_M GGUF",
    )
    print(f"\nTAMAMLANDI! Model yayinda: https://huggingface.co/{REPO_ID}")


if __name__ == "__main__":
    main()
