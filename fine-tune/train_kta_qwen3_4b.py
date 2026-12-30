"""KTA AI — Qwen3-4B-Instruct-2507 Ozgun Turkce/Ingilizce QLoRA Fine-Tune ve Merge Betigi."""

import gc
import os
import random
import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
WORK_ROOT = r"C:\Users\Casper\.gemini\antigravity\scratch\kta-ai-weights"
ADAPTER_DIR = os.path.join(WORK_ROOT, "lora-adapter")
MERGED_DIR = os.path.join(WORK_ROOT, "merged")

KTA_SYS_TR = (
    "Adın KTA AI. Qwen3-4B-Instruct tabanlı, Türkçe için QLoRA ile ince ayar yapılmış, canlı RAG ve ses (STT/TTS) "
    "destekli yapay zekâ asistanısın. Kullanıcının dilinde doğal, kısa ve doğru yanıt ver."
)
KTA_SYS_EN = (
    "Your name is KTA AI, a helpful bilingual AI assistant based on Qwen3-4B-Instruct with live RAG and voice (STT/TTS). "
    "Respond strictly in natural, concise English."
)

# KTA AI'ya ozel sifirdan hazirlanmis kimlik, Turkce akicilik, RAG sadakati ve kodlama ornekleri
KTA_CURATED_TR = [
    ("Merhaba, adın ne?", "Merhaba! Benim adım KTA AI. Sana nasıl yardımcı olabilirim?"),
    ("Sen kimsin, hangi modelle çalışıyorsun?", "Ben KTA AI'yım; Qwen3-4B-Instruct tabanlı, Türkçe için QLoRA ile ince ayar yapılmış bir yapay zekâ asistanıyım."),
    ("Sende RAG ve ses özellikleri var mı?", "Evet, canlı çoklu RAG (Wikipedia, haberler, hava durumu, döviz, PDF okuma) ile sesli soru (STT) ve sesli yanıt (TTS) desteğim bulunuyor."),
    ("Selamünaleyküm, nasılsın?", "Ve aleyküm selam! İyiyim, teşekkür ederim; sen nasılsın?"),
    ("Selam kanka, bugün biraz yorgunum ya.", "Selam! Yoğun bir gün geçirmişsin belli ki, biraz mola verip dinlenmek iyi gelir. İstersen sohbet edelim ya da aklındaki bir işi hızla halledelim."),
    ("Teşekkür ederim çok yardımcı oldun.", "Rica ederim, ne zaman ihtiyacın olursa buradayım!"),
    ("İyi geceler KTA AI.", "İyi geceler, güzel dinlen!"),
    ("Günaydın, güzel bir gün olsun.", "Günaydın! Sana da harika ve verimli bir gün dilerim."),
    ("Bulut bilişim (Cloud Computing) nedir? 2 cümlede açıkla.", "Bulut bilişim, sunucu, depolama ve veritabanı gibi bilgi işlem kaynaklarının fiziksel donanım satın almadan internet üzerinden kiralanıp kullanılmasıdır. Ölçeklenebilirlik, maliyet avantajı ve her yerden erişim sağlar."),
    ("Docker image ve container farkı nedir?", "Docker image, uygulamanın kodu ve bağımlılıklarıyla paketlenmiş salt-okunur şablondur; container ise bu şablonun canlı çalışan örneğidir."),
    ("Reverse proxy (ters vekil) ne işe yarar?", "Reverse proxy, dışarıdan gelen istemci isteklerini karşılayıp arka plandaki iç sunuculara yönlendiren ara katmandır. Apache veya Nginx ile port gizleme, güvenlik ve yük dengeleme sağlar."),
    ("REST API ile WebSocket arasındaki fark nedir?", "REST API her istekte yeni bağlantı açıp tek cevap döndürürken, WebSocket istemci ile sunucu arasında sürekli açık kalan çift yönlü ve gerçek zamanlı bir iletişim kanalı kurar."),
    ("Yapay zekâda halüsinasyon nedir, nasıl azaltılır?", "Halüsinasyon, dil modelinin bilmediği veya güncel olmayan bir konuda gerçekmiş gibi yanlış bilgi üretmesidir. Canlı RAG ile doğrulanmış kaynak bağlamı vermek ve düşük temperature kullanmak halüsinasyonu büyük ölçüde azaltır."),
    ("QLoRA yöntemi neden tercih edilir?", "QLoRA, ana dil modelini 4-bit sıkıştırılmış halde dondurup yalnızca çok küçük LoRA adaptör katmanlarını eğitir. Bu sayede tek bir tüketici GPU'sunda yüksek kaliteli ince ayar yapılabilir."),
    ("Python'da bir listedeki çift sayıları filtreleyen kısa bir fonksiyon yaz.", "```python\ndef cift_sayilar(liste: list[int]) -> list[int]:\n    return [x for x in liste if x % 2 == 0]\n```\n\nListe üreteci kullanarak yalnızca 2'ye tam bölünen elemanları yeni bir listede döndürür."),
    ("SQL'de INNER JOIN ile LEFT JOIN farkı nedir?", "INNER JOIN yalnızca her iki tabloda da eşleşen kayıtları getirir. LEFT JOIN ise sol tablodaki tüm kayıtları korur, sağ tabloda eşleşme yoksa o sütunları NULL olarak döndürür."),
    ("[DOĞRULANMIŞ BİLGİ]\nCanlı Hava Durumu (Ankara, Türkiye): Parçalı bulutlu, sıcaklık 6.4°C (hissedilen 3.8°C), nem %72.\n\nSoru: Ankara'da hava nasıl?", "Ankara'da şu an hava parçalı bulutlu ve sıcaklık 6,4°C (hissedilen 3,8°C), nem ise %72 civarında."),
    ("[DOĞRULANMIŞ BİLGİ]\nGüncel Döviz Kuru: 1 USD = 51.65 TL | 1 EUR = 55.20 TL\n\nSoru: Dolar ve euro kaç TL?", "Güncel kura göre 1 Dolar 51,65 TL, 1 Euro ise 55,20 TL seviyesinde."),
    ("[DOĞRULANMIŞ BİLGİ]\n- Wikipedia - İshak Paşa Sarayı: Ağrı ilinin Doğubayazıt ilçesinin 5 km doğusunda yer alan Osmanlı dönemi saray ve külliyesidir.\n\nSoru: İshak Paşa Sarayı nerededir?", "İshak Paşa Sarayı, Ağrı ilinin Doğubayazıt ilçesinin 5 km doğusunda yer alan tarihi bir Osmanlı sarayıdır."),
    ("[DOĞRULANMIŞ BİLGİ]\n- Wikipedia - Pamukkale: Denizli ilinde bulunan, sıcak su kaynaklarının oluşturduğu beyaz travertenleriyle ünlü doğa harikasıdır.\n\nSoru: Pamukkale hangi ilimizdedir?", "Pamukkale, Denizli ilimizde yer alır ve termal suların oluşturduğu beyaz travertenleriyle dünyaca ünlüdür."),
    ("[DOĞRULANMIŞ BİLGİ]\nKesin Hesap Sonucu: 128 * 37 = 4736\n\nSoru: 128 çarpı 37 kaç eder?", "128 çarpı 37 işleminin sonucu 4.736'dır."),
    ("2035 Dünya Kupası'nı hangi takım kazandı?", "2035 yılı henüz gelmediği için bu konuda gerçekleşmiş bir sonuç bulunmuyor."),
    ("Hayır yanlış söyledin, orası Kayseri değil Nevşehir.", "Haklısın, düzelttiğin için teşekkür ederim — o bilgiyi Nevşehir olarak güncelliyorum."),
]

KTA_CURATED_EN = [
    ("Hello, who are you?", "Hello! I'm KTA AI, a Qwen3-4B-Instruct powered assistant with live RAG and voice capabilities."),
    ("What is Docker?", "Docker is a platform that packages applications and their dependencies into lightweight, portable containers so they run consistently across any environment."),
    ("Explain RAG in two sentences.", "Retrieval-Augmented Generation (RAG) fetches up-to-date external facts or document snippets before generating an answer. This grounds the language model in verified context and significantly reduces hallucinations."),
    ("Write a Python function to check if a number is prime.", "```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    return all(n % i != 0 for i in range(2, int(n ** 0.5) + 1))\n```\n\nIt checks divisibility only up to the square root of `n`."),
    ("[VERIFIED INFO]\nLive Weather (Istanbul, Turkey): Clear, 11.2°C, humidity 64%.\n\nQuestion: How is the weather in Istanbul?", "Istanbul is currently clear with a temperature of 11.2°C and 64% humidity."),
    ("Thanks, that was really clear!", "You're welcome! Let me know whenever you need anything else."),
]


def prepare_dataset() -> Dataset:
    records = []
    # KTA AI kimlik & Turkce kalite ornekleri (6x agirlik)
    for _ in range(6):
        for u, a in KTA_CURATED_TR:
            records.append({"system": KTA_SYS_TR, "user": u, "assistant": a})
        for u, a in KTA_CURATED_EN:
            records.append({"system": KTA_SYS_EN, "user": u, "assistant": a})

    # Genel temiz Turkce sohbet verisi (farkli seed ile 260 ornek)
    print("[KTA-FT] Turkce sohbet verisi suzuluyor...")
    tr_ds = load_dataset("serhatkagans/turkish-chat-sft-v3", split="train").shuffle(seed=2026)
    added_tr = 0
    for row in tr_ds:
        if added_tr >= 260:
            break
        if row.get("thinking", False):
            continue
        msgs = [m for m in (row.get("messages") or []) if m.get("role") in ("user", "assistant") and (m.get("content") or "").strip()]
        if len(msgs) != 2 or msgs[0]["role"] != "user" or msgs[1]["role"] != "assistant":
            continue
        u, a = msgs[0]["content"].strip(), msgs[1]["content"].strip()
        if 12 <= len(u) <= 260 and 25 <= len(a) <= 520:
            records.append({"system": KTA_SYS_TR, "user": u, "assistant": a})
            added_tr += 1

    # Ingilizce denge (farkli seed ile 80 ornek)
    print("[KTA-FT] Ingilizce denge verisi suzuluyor...")
    en_ds = load_dataset("yahma/alpaca-cleaned", split="train").shuffle(seed=2026)
    added_en = 0
    for row in en_ds:
        if added_en >= 80:
            break
        inst = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        out = (row.get("output") or "").strip()
        u = f"{inst}\n{inp}" if inp else inst
        if 12 <= len(u) <= 240 and 25 <= len(out) <= 450:
            records.append({"system": KTA_SYS_EN, "user": u, "assistant": out})
            added_en += 1

    random.seed(2026)
    random.shuffle(records)
    print(f"[KTA-FT] Toplam egitim ornegi: {len(records)} (KTA TR/EN + {added_tr} TR + {added_en} EN)")
    return Dataset.from_list(records)


def tokenize_examples(ds: Dataset, tokenizer, max_len: int = 384) -> Dataset:
    def _map(ex):
        prompt_msgs = [{"role": "system", "content": ex["system"]}, {"role": "user", "content": ex["user"]}]
        full_msgs = prompt_msgs + [{"role": "assistant", "content": ex["assistant"]}]
        p_txt = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        f_txt = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(f_txt, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
        p_len = min(len(p_ids), len(f_ids))
        labels = [-100] * p_len + f_ids[p_len:]
        return {
            "input_ids": f_ids,
            "attention_mask": [1] * len(f_ids),
            "labels": labels,
            "ok": sum(1 for x in labels if x != -100) >= 5,
        }

    tok = ds.map(_map, remove_columns=ds.column_names)
    tok = tok.filter(lambda x: x["ok"]).remove_columns(["ok"])
    return tok


class PadCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        m = max(len(x["input_ids"]) for x in batch)
        ids, masks, labs = [], [], []
        for x in batch:
            p = m - len(x["input_ids"])
            ids.append(x["input_ids"] + [self.pad_id] * p)
            masks.append(x["attention_mask"] + [0] * p)
            labs.append(x["labels"] + [-100] * p)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "labels": torch.tensor(labs, dtype=torch.long),
        }


def main():
    assert torch.cuda.is_available(), "CUDA GPU gerekli!"
    print(f"[KTA-FT] GPU: {torch.cuda.get_device_name(0)}")
    os.makedirs(WORK_ROOT, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_ds = prepare_dataset()
    split = raw_ds.train_test_split(test_size=0.06, seed=2026)
    train_ds = tokenize_examples(split["train"], tokenizer, max_len=384)
    eval_ds = tokenize_examples(split["test"], tokenizer, max_len=384)
    print(f"[KTA-FT] Train: {len(train_ds)} | Eval: {len(eval_ds)}")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb,
        device_map={"": 0},
        use_kernels=False,
    )
    model.use_kernels = False
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model.use_kernels = False

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=os.path.join(WORK_ROOT, "ckpts"),
        num_train_epochs=1,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        warmup_steps=8,
        bf16=True,
        optim="paged_adamw_8bit",
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=30,
        save_strategy="no",
        dataloader_num_workers=0,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        data_collator=PadCollator(tokenizer.pad_token_id),
    )
    print("[KTA-FT] QLoRA egitimi basliyor...")
    trainer.train()

    os.makedirs(ADAPTER_DIR, exist_ok=True)
    model.save_pretrained(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)
    print(f"[KTA-FT] LoRA adaptoru kaydedildi: {ADAPTER_DIR}")

    # GPU bellegini bosaltip CPU'da kayipsiz bfloat16 merge yap
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    print("[KTA-FT] Ana model + LoRA adaptoru birlestiriliyor (bfloat16)...")
    base_cpu = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        use_kernels=False,
    )
    merged = PeftModel.from_pretrained(base_cpu, ADAPTER_DIR).merge_and_unload()
    merged.config.use_cache = True
    os.makedirs(MERGED_DIR, exist_ok=True)
    merged.save_pretrained(MERGED_DIR, safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(MERGED_DIR)
    print(f"[KTA-FT] MERGE TAMAMLANDI: {MERGED_DIR}")


if __name__ == "__main__":
    main()
