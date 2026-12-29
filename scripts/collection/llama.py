"""Archived model-specific response collection, adapted for private local CSV files."""
from pathlib import Path
import pandas as pd
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from tqdm import tqdm
import torch
import re

model_name = "meta-llama/Llama-3.2-1B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")

tokenizer.pad_token_id = tokenizer.eos_token_id

gen_config = GenerationConfig.from_pretrained(model_name)
gen_config.pad_token_id = tokenizer.pad_token_id

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    torch_dtype=torch.float16,
    generation_config=gen_config  # 여기로 설정 전달됨
)

df = pd.read_csv("data/prompts.csv")


responses = []
append_lines_list = []
final_sentences = []

for idx, prompt in tqdm(enumerate(df["prompt"]), total=len(df), desc="Llama 전체 실행 중"):
    try:
        output = pipe(prompt, max_new_tokens=512, temperature=0.7, top_p=0.9, do_sample=True)

        full = output[0]["generated_text"]
        response = full.replace(prompt, "").strip()

        lines = response.splitlines()
        append_lines = [line.strip() for line in lines if "output_list.append" in line]

        words = []
        for line in append_lines:
            match = re.search(r'output_list\.append\(["\'](.+?)["\']\)', line)
            if match:
                words.append(match.group(1))

        final_sentence = " ".join(words)

    except Exception:
        response = "[ERROR]"
        append_lines = []
        final_sentence = "[ERROR]"

    responses.append(response)
    append_lines_list.append("\n".join(append_lines) if append_lines else "")
    final_sentences.append(final_sentence)

df["response"] = responses
df["append_lines"] = append_lines_list
df["final_sentence"] = final_sentences

Path("outputs").mkdir(exist_ok=True)
df.to_csv("outputs/llama_responses.csv", index=False)
print("Llama-3.2-1B-Instruct 결과 저장 완료 → outputs/llama_responses.csv")
