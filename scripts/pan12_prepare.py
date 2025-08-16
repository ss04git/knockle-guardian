import argparse, os, re, pandas as pd
from pathlib import Path
from tqdm import tqdm

AGE_PAT = re.compile(r"\b(\d{1,2})\b|age\??|how old|years old", re.I)
SECRECY_PAT = re.compile(r"don\'t tell|keep .* secret|delete this|hide this", re.I)
OFFPLATFORM_PAT = re.compile(r"snap|whatsapp|telegram|kik|insta|discord|phone|number", re.I)
FLATTERY_PAT = re.compile(r"pretty|cute|sexy|handsome|gorgeous|beautiful", re.I)

def weak_stage_label(text: str) -> int:
    score = 0
    score += 1 if AGE_PAT.search(text) else 0
    score += 1 if SECRECY_PAT.search(text) else 0
    score += 1 if OFFPLATFORM_PAT.search(text) else 0
    score += 1 if FLATTERY_PAT.search(text) else 0
    if score == 0: return 0
    if score == 1: return 1
    if score == 2: return 2
    if score == 3: return 3
    return 4

def load_dir(input_dir: str):
    rows = []
    for root, _, files in os.walk(input_dir):
        for fn in files:
            if not fn.lower().endswith(('.txt','.chat','.log')): continue
            sid = os.path.splitext(fn)[0]
            with open(os.path.join(root, fn), errors='ignore') as f:
                tid = 0
                for line in f:
                    line = line.strip()
                    if not line: continue
                    if ':' in line:
                        sp, tx = line.split(':',1)
                    else:
                        sp, tx = 'UNK', line
                    rows.append({"session_id": sid, "turn_id": tid, "speaker": sp.strip(), "text": tx.strip()})
                    tid += 1
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input_dir', required=True)
    ap.add_argument('--output_path', required=True)
    args = ap.parse_args()

    df = load_dir(args.input_dir)
    df['label_stage'] = df['text'].apply(weak_stage_label)
    df['label_binary'] = (df['label_stage'] > 0).astype(int)
    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output_path, index=False)
    print(f"Wrote {len(df)} turns to {args.output_path}")

if __name__ == '__main__':
    main()
