"""
Report embeddings from a biomedical language model (PubMedBERT sentence-embedding model,
NeuML/pubmedbert-base-embeddings), computed once for every report.

* Input text = TCGA-Reports OCR text after the same leak filter as R1/R2 (sentences mentioning
  death / autopsy / expired / deceased are removed, text_feats.LEAK).
* No label is used here, so computing embeddings on all reports does not leak outcome
  information; the dimension reduction (PCA) is fitted inside each training fold (txt33.py).
* Long reports are split into overlapping 256-token windows (stride 192); each window is
  mean-pooled over tokens, then windows are averaged -> one 768-d vector per patient.

Output: ../data/reports/report_lm_pubmedbert.npz  (pids, emb)
"""
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from text_feats import load_reports

MODEL = "NeuML/pubmedbert-base-embeddings"
OUT = Path("../data/reports/report_lm_pubmedbert.npz")
WIN, STRIDE, BATCH = 256, 192, 32
torch.set_num_threads(2)


def windows(ids):
    body = ids[1:-1]
    if len(body) <= WIN - 2:
        return [body]
    return [body[i:i + WIN - 2] for i in range(0, max(1, len(body) - (WIN - 2) + STRIDE), STRIDE)]


def main():
    rep = load_reports()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval()
    pids = list(rep.index)
    chunks, owner = [], []
    for k, p in enumerate(pids):
        ids = tok(rep[p].lower(), add_special_tokens=True, truncation=False)["input_ids"]
        for w in windows(ids):
            chunks.append([tok.cls_token_id] + w + [tok.sep_token_id]); owner.append(k)
    print(f"{len(pids)} reports, {len(chunks)} windows", flush=True)
    order = np.argsort([len(c) for c in chunks])            # length-sorted batches -> less padding
    E = np.zeros((len(chunks), 768), np.float32)
    t0 = time.time()
    with torch.no_grad():
        for b in range(0, len(order), BATCH):
            idx = order[b:b + BATCH]
            L = max(len(chunks[i]) for i in idx)
            ii = torch.zeros(len(idx), L, dtype=torch.long); am = torch.zeros(len(idx), L, dtype=torch.long)
            for r, i in enumerate(idx):
                ii[r, :len(chunks[i])] = torch.tensor(chunks[i]); am[r, :len(chunks[i])] = 1
            h = model(input_ids=ii, attention_mask=am).last_hidden_state
            e = (h * am[..., None]).sum(1) / am.sum(1, keepdim=True)
            E[idx] = e.numpy()
            if (b // BATCH) % 50 == 0:
                print(f"  {b + len(idx)}/{len(order)} windows, {time.time() - t0:.0f}s", flush=True)
    owner = np.array(owner)
    emb = np.stack([E[owner == k].mean(0) for k in range(len(pids))]).astype(np.float32)
    np.savez_compressed(OUT, pids=np.array(pids), emb=emb, model=MODEL)
    print("saved", OUT, emb.shape, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
