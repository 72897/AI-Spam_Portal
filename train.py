"""Trains the model and measures it on messages it has never seen: python train.py"""
import json
import math
import random
from collections import Counter
from pathlib import Path

from model import FILE, features, score

DATA = Path(__file__).parent / "data" / "SMSSpamCollection.tsv"
LIMIT = 0.5


def load(path=DATA):
    """Copies are dropped. Otherwise the same message could be in the training and in the test."""
    seen, messages = set(), []
    for line in path.read_text(encoding="utf-8").splitlines():
        label, _, text = line.partition("\t")
        key = " ".join(text.lower().split())
        if key and key not in seen:
            seen.add(key)
            messages.append((text, int(label == "spam")))
    return messages


def split(messages, part=0.2, seed=7):
    """Keep the same share of spam in both parts."""
    rng, train, test = random.Random(seed), [], []
    for label in (0, 1):
        group = [item for item in messages if item[1] == label]
        rng.shuffle(group)
        cut = round(len(group) * part)
        test += group[:cut]
        train += group[cut:]
    rng.shuffle(train)
    return train, test


def fit(messages, rounds=25, rate=0.3, decay=1e-5, seed=7):
    rows = [(features(text), label) for text, label in messages]
    counts = Counter(item for found, _ in rows for item in found)
    # Something that came only once or twice teaches nothing about other messages
    rows = [([item for item in found if counts[item] >= 3], label) for found, label in rows]
    weights, bias, rng = {}, 0.0, random.Random(seed)
    for turn in range(rounds):
        rng.shuffle(rows)
        step = rate / (1 + turn)
        for found, label in rows:
            total = bias + sum(weights.get(item, 0.0) for item in found)
            error = label - 1 / (1 + math.exp(-max(-30.0, min(30.0, total))))
            bias += step * error
            for item in found:
                old = weights.get(item, 0.0)
                weights[item] = old + step * (error - decay * old)
    return {item: round(value, 3) for item, value in weights.items() if abs(value) >= 0.02}, round(bias, 3)


def measure(weights, bias, messages):
    table = Counter((label, int(score(weights, bias, text) >= LIMIT)) for text, label in messages)
    hit, missed, wrong, right = table[1, 1], table[1, 0], table[0, 1], table[0, 0]
    precision, recall = hit / max(1, hit + wrong), hit / max(1, hit + missed)
    return {
        "tested": len(messages),
        "accuracy": round((hit + right) / len(messages), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / max(1e-9, precision + recall), 4),
        "spam_found": hit, "spam_missed": missed, "false_alarms": wrong, "normal_passed": right,
    }


def main():
    train, test = split(load())
    weights, bias = fit(train)
    report = {"trained_on": len(train), **measure(weights, bias, test)}
    data = {"report": report, "bias": bias, "weights": dict(sorted(weights.items()))}
    FILE.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
