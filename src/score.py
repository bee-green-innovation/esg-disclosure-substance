import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from openai import OpenAI

from common import ITEMS, ROOT, topic_of

SYSTEM = (ROOT / "prompt" / "system.txt").read_text(encoding="utf-8").strip()
USER = (ROOT / "prompt" / "user.txt").read_text(encoding="utf-8").strip()


def parse(content):
    obj = json.loads(content[content.index("{"):content.rindex("}") + 1])
    assert all(obj[i] in (0, 1, 2, 3) for i in ITEMS)
    assert obj["pillar"] in ("E", "S", "G")
    return obj


def call(client, model, text):
    for _ in range(2):
        r = client.chat.completions.create(
            model=model, temperature=0.2, top_p=0.95, max_tokens=512,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": USER.format(passage=text)}])
        try:
            return parse(r.choices[0].message.content)
        except (ValueError, KeyError, AssertionError, TypeError):
            continue
    return None


def score(client, model, text, calls):
    out = [o for o in (call(client, model, text) for _ in range(calls)) if o is not None]
    if not out:
        return None
    row = {}
    for i in ITEMS:
        values = [o[i] for o in out]
        row[i] = int(np.floor(np.median(values)))
        for r in range(calls):
            row[f"{i}_{r + 1}"] = values[r % len(values)]
    pillars = [o["pillar"] for o in out]
    row["pillar"] = max(set(pillars), key=pillars.count)
    row["ic_flag"] = sum(bool(o.get("ic_flag")) for o in out) * 2 > len(out)
    row["topic"] = topic_of(text, row["pillar"])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("passages")
    ap.add_argument("out")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V3-0324")
    ap.add_argument("--calls", type=int, default=3)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    df = pd.read_csv(args.passages, dtype={"firm_id": str})
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda t: score(client, args.model, t, args.calls), df.text))
    ok = [i for i, r in enumerate(results) if r is not None]
    out = pd.concat([df.iloc[ok].reset_index(drop=True), pd.DataFrame([results[i] for i in ok])], axis=1)
    out.to_csv(args.out, index=False)
    print(f"scored {len(ok)} of {len(df)}")


if __name__ == "__main__":
    main()
