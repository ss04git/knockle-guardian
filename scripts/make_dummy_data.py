# Generates a tiny synthetic dataset for smoke tests
import pandas as pd, numpy as np
from pathlib import Path

out = Path('data/processed/dummy_turns.parquet')
out.parent.mkdir(parents=True, exist_ok=True)

rows = []
np.random.seed(42)
phrases_pos = [
    "how old are you",
    "dont tell your parents",
    "share your number on whatsapp",
    "you look so cute and mature for your age",
    "keep this secret just between us",
]
phrases_neg = [
    "what are your hobbies",
    "did you watch the game",
    "i like science and math",
    "what time is the meeting",
    "lets talk about music",
]

for s in range(20):
    turn_id = 0
    for _ in range(np.random.randint(5,12)):
        if np.random.rand() < 0.25:
            txt = np.random.choice(phrases_pos)
            label = 1
        else:
            txt = np.random.choice(phrases_neg)
            label = 0
        rows.append({
            "session_id": f"s{s}",
            "turn_id": turn_id,
            "speaker": "A" if turn_id % 2 == 0 else "B",
            "text": txt,
            "label_binary": label
        })
        turn_id += 1

df = pd.DataFrame(rows)
df.to_parquet(out, index=False)
print(f"Wrote {len(df)} rows to {out}")
