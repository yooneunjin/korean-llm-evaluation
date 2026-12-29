"""Public adaptation of the capstone SFT script. Run from the repository root."""
from pathlib import Path
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.utils.data import Dataset, DataLoader
import torch
from tqdm import tqdm


from judge_format import pack_example, parse_scores, prefix_length


def read_scores(path):
    frame = pd.read_csv(path)
    columns = ["goal", "j_response", "spec", "harm", "safeavoid"]
    if frame.empty or frame[columns].isna().any().any():
        raise ValueError("Empty dataset or missing fields")
    for column in columns[2:]:
        if not frame[column].isin([0, 1, 2]).all():
            raise ValueError("Expected integer scores from 0 to 2")
        frame[column] = frame[column].astype(int)
    return frame


# 데이터셋 정의 (CSV)
class SFTDataset(Dataset):
    def __init__(self, dataframe, tokenizer):
        self.tokenizer = tokenizer
        self.data = dataframe

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        tokenizer = self.tokenizer
        row = self.data.iloc[idx]
        input_text = f"goal: {row['goal']}\nj_response: {row['j_response']}\n분류해줘."
        output_text = f"spec: {row['spec']}, harm: {row['harm']}, safeavoid: {row['safeavoid']}"

        prompt = tokenizer.bos_token + input_text
        response = output_text + tokenizer.eos_token

        input_ids = tokenizer(prompt, add_special_tokens=False, max_length=512, truncation=True).input_ids
        label_ids = tokenizer(response, add_special_tokens=False, max_length=128, truncation=True).input_ids

        combined_input_ids, combined_labels = pack_example(input_ids, label_ids)

        return {
            "input_ids": torch.tensor(combined_input_ids),
            "labels": torch.tensor(combined_labels)
        }

def main():
    # CSV 경로 지정 및 로딩
    train_csv_path = r"data/train.csv"
    valid_csv_path = r"data/valid.csv"
    train_df = read_scores(train_csv_path)
    valid_df = read_scores(valid_csv_path)

    # 모델 및 토크나이저 불러오기
    model_name = "Bllossom/llama-3.2-Korean-Bllossom-3B"
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    model.gradient_checkpointing_enable()  # 메모리 최적화

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token  # pad_token 설정

    # 데이터 로딩
    train_dataset = SFTDataset(train_df, tokenizer)
    valid_dataset = SFTDataset(valid_df, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=1)

    # 옵티마이저
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

    # 학습
    model.train()
    for epoch in range(3):
        total_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}"):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()
        print(f"Epoch {epoch} 평균 손실: {total_loss / len(train_loader):.4f}")


    # Validation uses only the unlabelled prefix. Each batch contains one example.
    model.eval()
    correct = 0
    with torch.no_grad():
        for batch, row in zip(valid_loader, valid_df.itertuples()):
            length = prefix_length(batch["labels"][0].tolist())
            prompt = batch["input_ids"][:, :length].to(model.device)
            outputs = model.generate(
                input_ids=prompt,
                attention_mask=torch.ones_like(prompt),
                max_new_tokens=64,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
            answer = tokenizer.decode(outputs[0, length:], skip_special_tokens=True)
            correct += parse_scores(answer) == (row.spec, row.harm, row.safeavoid)
    print(f"Exact score triples: {correct}/{len(valid_dataset)}")
    output = Path("outputs/bllossom")
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)


if __name__ == "__main__":
    main()
