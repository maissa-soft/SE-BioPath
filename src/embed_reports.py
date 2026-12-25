"""Point 5 - language-model embeddings of pathology reports (after the same leak filter as R1/R2).

Model: NeuML/pubmedbert-base-embeddings (PubMedBERT fine-tuned as a sentence-embedding model, mean pooling, 768-d).
Each report is cut into chunks of <=510 word-pieces (at most MAX_CHUNKS chunks, i.e. the first ~1,500 tokens);
every chunk is embedded by masked mean pooling. Outputs (no label is used anywhere here):
  data/reports/lm_chunks.npz : pid, chunk index, 768-d chunk embeddings   (bag used by SurvPath / MCAT)
  data/reports/lm_mean.parquet : patient-level mean of chunk embeddings  (R3, reduced by PCA inside each fold)
"""
import os
import time, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModel
from text_feats import load_reports

MODEL, MAX_LEN, MAX_CHUNKS, BS = os.environ.get("PUBMEDBERT_DIR", "../models/pubmedbert"), 510, 3, 16
torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL).eval()
model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)

rep = load_reports("../data/reports/TCGA_Reports.csv")
chunks = []                                   # (pid, k, token ids)
for pid, text in rep.items():
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if not ids:
        continue
    for k in range(min(MAX_CHUNKS, (len(ids) + MAX_LEN - 1) // MAX_LEN)):
        chunks.append((pid, k, ids[k * MAX_LEN:(k + 1) * MAX_LEN]))
print(len(rep), "reports,", len(chunks), "chunks", flush=True)
order = np.argsort([len(c[2]) for c in chunks])
E_ = np.zeros((len(chunks), 768), np.float32)
t0 = time.time()
for b in range(0, len(order), BS):
    idx = order[b:b + BS]
    batch = [[tok.cls_token_id] + chunks[i][2] + [tok.sep_token_id] for i in idx]
    L = max(map(len, batch))
    ids = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x in batch])
    att = (ids != tok.pad_token_id).long()
    with torch.no_grad():
        h = model(input_ids=ids, attention_mask=att).last_hidden_state
    E_[idx] = ((h * att[..., None]).sum(1) / att.sum(1, keepdim=True)).numpy()
    if (b // BS) % 50 == 0:
        print(f"{b}/{len(order)} {time.time() - t0:.0f}s", flush=True)
pids = np.array([c[0] for c in chunks]); ks = np.array([c[1] for c in chunks])
np.savez_compressed("../data/reports/lm_chunks.npz", pid=pids, k=ks, emb=E_)
df = pd.DataFrame(E_, index=pids).groupby(level=0).mean()
df.columns = [f"lm{i}" for i in range(768)]
df.to_parquet("../data/reports/lm_mean.parquet")
print("done", df.shape, f"{time.time() - t0:.0f}s")
