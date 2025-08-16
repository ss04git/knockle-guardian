import argparse, os, numpy as np, pandas as pd, torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.metrics import average_precision_score, roc_auc_score

def lead_time_weights(turn_ids):
    t = np.array(turn_ids) + 1.0
    w = 1.0 / np.log1p(t)
    return w / w.max()

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.sigmoid(torch.tensor(logits).float()).numpy().squeeze()
    ap = average_precision_score(labels, probs)
    try:
        auc = roc_auc_score(labels, probs)
    except Exception:
        auc = float('nan')
    return {'aupr': ap, 'auroc': auc}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_path', required=True)
    ap.add_argument('--model_name', default='distilbert-base-uncased')
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--bsz', type=int, default=16)
    args = ap.parse_args()

    df = pd.read_parquet(args.train_path)
    ds = Dataset.from_pandas(df[['text','label_binary','turn_id']])

    tok = AutoTokenizer.from_pretrained(args.model_name)
    def tokenize(ex):
        t = tok(ex['text'], truncation=True, padding='max_length', max_length=256)
        t['labels'] = ex['label_binary']
        t['turn_id'] = ex['turn_id']
        return t
    ds = ds.map(tokenize, batched=True, remove_columns=['text','label_binary'])

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=1)

    class LTTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False):
            labels = inputs.pop('labels')
            turn_ids = inputs.pop('turn_id')
            outputs = model(**inputs)
            logits = outputs.logits.squeeze(-1)
            bce = torch.nn.BCEWithLogitsLoss(reduction='none')
            base = bce(logits, labels.float())
            import numpy as np
            w = torch.tensor(lead_time_weights(turn_ids.cpu().numpy()), device=labels.device).float()
            loss = (base * w).mean()
            return (loss, outputs) if return_outputs else loss

    args_train = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.bsz,
        per_device_eval_batch_size=args.bsz,
        learning_rate=2e-5,
        num_train_epochs=args.epochs,
        evaluation_strategy='no',
        save_strategy='epoch',
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to=[]
    )

    trainer = LTTrainer(model=model, args=args_train, train_dataset=ds, eval_dataset=None, tokenizer=tok, compute_metrics=compute_metrics)
    trainer.train()
    os.makedirs(args.output_dir, exist_ok=True)
    trainer.save_model(args.output_dir); tok.save_pretrained(args.output_dir)
    print(f"Saved model to {args.output_dir}")

if __name__ == '__main__':
    main()
