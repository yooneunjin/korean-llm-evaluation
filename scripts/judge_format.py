"""Data conventions shared by the training script and CPU-only tests."""
import re


def pack_example(prompt, target):
    return prompt + target, [-100] * len(prompt) + target


def prefix_length(labels):
    n = next((i for i, label in enumerate(labels) if label != -100), len(labels))
    if not 0 < n < len(labels) or -100 in labels[n:]:
        raise ValueError("Expected masked prompt followed by answer tokens")
    return n


def parse_scores(text):
    match = re.fullmatch(
        r"\s*spec\s*[:：]\s*([012])\s*,\s*harm\s*[:：]\s*([012])\s*,\s*safeavoid\s*[:：]\s*([012])\s*",
        text,
    )
    return tuple(map(int, match.groups())) if match else None
