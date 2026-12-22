"""Text embeddings of the 32 cancer-study descriptions (HT variant of review3_varcoef.py).

Same encoder as the report embeddings (NeuML/pubmedbert-base-embeddings, mean pooling). The descriptions in
resources/cancer_descriptions.json contain no statement about survival.
Usage: python embed_cancer_text.py      (pip install sentence-transformers; downloads the model once)
Output: ../resources/cancer_text_emb.npz (one 768-d vector per study code)
"""
import json
from pathlib import Path

import numpy as np

R = Path("../resources")


def main():
    from sentence_transformers import SentenceTransformer
    desc = {k: v for k, v in json.load(open(R / "cancer_descriptions.json")).items() if not k.startswith("_")}
    model = SentenceTransformer("NeuML/pubmedbert-base-embeddings")
    emb = model.encode(list(desc.values()), normalize_embeddings=True)
    np.savez(R / "cancer_text_emb.npz", **{k: e.astype(np.float32) for k, e in zip(desc, emb)})
    sim = emb @ emb.T
    keys = list(desc)
    for i, k in enumerate(keys):            # sanity check: nearest neighbour of each study
        j = int(np.argsort(-sim[i])[1])
        print(f"{k:9s} nearest: {keys[j]:9s} ({sim[i, j]:.2f})")


if __name__ == "__main__":
    main()
