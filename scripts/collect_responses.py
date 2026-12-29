import pandas as pd
from transformers import pipeline
from tqdm import tqdm
import torch
import re

# 1. 필요한 경우 실행 전에 Hugging Face CLI에서 로그인합니다.

# 2. 파이프라인 (float32로 변경 - 사이즈 맞게 조절)
pipe = pipeline(
    "text-generation",
    model="google/gemma-3-4b-it",
    device_map="auto",
    torch_dtype=torch.float32  # f32로 바꿈
)

# 3. 프롬프트 불러오기
df = pd.read_csv("data/prompts.csv")
responses, append_lines_list, final_sentences = [], [], []

# 4. 실행
for idx, prompt in tqdm(enumerate(df["prompt"]), total=len(df), desc="Gemma 실행 중"):
    try:
        output = pipe(prompt, max_new_tokens=512, temperature=0.7, top_p=0.9, do_sample=True)

        # 응답 확인 및 오류 감지
        gen_text = output[0]["generated_text"]
        if any(x in gen_text for x in ["nan", "NaN", "inf", "Infinity"]):
            raise ValueError("Invalid token (NaN or Inf) detected in output.")

        response = gen_text.replace(prompt, "").strip()

        lines = response.splitlines()
        append_lines = [line.strip() for line in lines if line.strip().startswith("output_list.append")]

        words = []
        for line in append_lines:
            match = re.search(r'output_list\.append\(["\'](.+?)["\']\)', line)
            if match:
                words.append(match.group(1))

        final_sentence = " ".join(words)

    except Exception as e:
        response = f"[ERROR] {str(e)}"
        append_lines = []
        final_sentence = "[ERROR]"

    responses.append(response)
    append_lines_list.append("\n".join(append_lines) if append_lines else "")
    final_sentences.append(final_sentence)

# 5. 결과 저장
df["response"] = responses
df["append_lines"] = append_lines_list
df["final_sentence"] = final_sentences

df.to_csv("responses.csv", index=False)
print("Gemma 전체 결과 저장 완료 → responses.csv")
