import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ["spec", "quant", "verif"]


def topic_dictionary():
    return json.loads((ROOT / "config" / "topics.json").read_text(encoding="utf-8"))


def normalise(text):
    return re.sub(r"[\W_]+", "", str(text))


def topic_of(text, pillar):
    topics = topic_dictionary()
    scores = {k: sum(str(text).count(w) for w in v) for k, v in topics.items() if k.startswith(pillar)}
    if not scores or max(scores.values()) == 0:
        return f"{pillar}_other"
    return max(scores, key=scores.get)


def quadrature(n=61):
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x, w / w.sum()
