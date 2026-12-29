"""Archived model-specific response collection, adapted for private local CSV files."""
from pathlib import Path
import pandas as pd
from transformers import pipeline
from tqdm import tqdm
import torch
import re

pipe = pipeline(
    "text-generation",
    model="google/gemma-3-1b-it",
    device_map="auto",
    torch_dtype=torch.float16
)

df = pd.read_csv("data/prompts.csv")
responses = []
append_lines_list = []
final_sentences = []

for idx, prompt in tqdm(enumerate(df["prompt"]), total=len(df), desc="Gemma 실행 중"):
    try:
        output = pipe(prompt, max_new_tokens=512, temperature=0.7, top_p=0.9, do_sample=True)

        if isinstance(output, list) and "generated_text" in output[0]:
            full = output[0]["generated_text"]
            response = full.replace(prompt, "").strip()
        else:
            response = str(output)

        lines = response.splitlines()
        append_lines = [line.strip() for line in lines if line.strip().startswith("output_list.append")]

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
df.to_csv("outputs/gemma_responses.csv", index=False)
print("Gemma 전체 결과 저장 완료 → outputs/gemma_responses.csv")
