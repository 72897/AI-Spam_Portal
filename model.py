"""Tells how much a message looks like known spam. Logistic regression in plain Python, so it needs no packages."""
import json
import math
import re
from pathlib import Path

FILE = Path(__file__).with_name("model.json")
WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?|[£$€₹]|!")


def features(text):
    """Words, pairs of words and the shape of numbers and links. Digits are replaced, because they never come twice."""
    text = text.lower()
    found = set()
    if re.search(r"https?://|www\.|\b\w+\.(?:com|net|co|uk|in|org)\b", text):
        found.add("<link>")
    if re.search(r"(?<!\d)\d{4,6}(?!\d)", text):
        found.add("<short number>")
    if re.search(r"(?<!\d)\+?\d[\d -]{8,}\d", text):
        found.add("<phone>")
    if re.search(r"[£$€₹]\s?\d|\brs\.? ?\d", text):
        found.add("<money>")
    words = WORD.findall(text)
    found.update(words)
    found.update(f"{a} {b}" for a, b in zip(words, words[1:]))
    return found


def score(weights, bias, text):
    total = bias + sum(weights.get(feature, 0.0) for feature in features(text))
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, total))))


class Model:
    def __init__(self, path=FILE):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.weights, self.bias, self.report = data["weights"], data["bias"], data["report"]

    def check(self, text):
        """Return the probability, or None when the model knows too few of the words, for example in Hindi."""
        words = set(WORD.findall(text.lower()))
        known = sum(word in self.weights for word in words)
        if known < 3 or known < len(words) / 3:
            return None
        return score(self.weights, self.bias, text)

    def reasons(self, text, most=5):
        """The words that spoke most for spam."""
        found = [(self.weights[item], item) for item in features(text) if self.weights.get(item, 0) > 0.3]
        return [item for _, item in sorted(found, reverse=True)[:most]]
