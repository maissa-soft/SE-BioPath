"""
04 - SE-BioPath (version corrigée) + baselines neuronales.

Conventions (harmonisées, cf. remarques 3.3/3.5) :
  d = dimension des tokens (32 ou 64, sélectionnée par CV interne), F = dimension de fusion = d,
  activation GELU partout sauf la porte SE (sigmoïde) ; Transformer pre-LN, 4 têtes, L couches.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_


# ============================================================================ building blocks
class Block(nn.Module):
    """Pre-LN Transformer block that keeps its attention weights (for interpretability)."""
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)
        self.last_attn = None

    def forward(self, x):
        h = self.ln1(x)
        a, w = self.att(h, h, h, need_weights=True, average_attn_weights=False)
        self.last_attn = w.detach()                   # (B, heads, T, T)
        x = x + self.drop(a)
        return x + self.drop(self.ff(self.ln2(x)))


class FFNBlock(nn.Module):
    """Ablation 'Transformer -> MLP': same per-token FFN, no token mixing."""
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.last_attn = None

    def forward(self, x):
        return x + self.ff(self.ln(x))


class AttnPool(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.att = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ln = nn.LayerNorm(d)

    def forward(self, h):
        q = self.q.expand(h.size(0), -1, -1)
        z, w = self.att(q, self.ln(h), self.ln(h), need_weights=True)   # w: (B, 1, T) averaged over heads
        return z.squeeze(1), w.squeeze(1)


class TokenSequenceSummarizer(nn.Module):
    """L blocks + learned attention pooling + pre-Transformer residual shortcut (z = MLP(z_ctx + z_res))."""
    def __init__(self, d, out_dim, n_layers, heads, dropout, mixing=True):
        super().__init__()
        blk = Block if mixing else FFNBlock
        self.blocks = nn.ModuleList([blk(d, heads, dropout) for _ in range(n_layers)])
        self.pool = AttnPool(d, heads, dropout)
        self.ln_res = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, out_dim), nn.GELU(), nn.Dropout(dropout))

    def forward(self, h0):
        h = h0
        for b in self.blocks:
            h = b(h)
        z_ctx, alpha = self.pool(h)
        z_res = self.ln_res(h0.mean(1))
        return self.head(z_ctx + z_res), alpha

    def self_attention(self):
        return [b.last_attn for b in self.blocks if b.last_attn is not None]


class PathwayTokenizer(nn.Module):
    """h_k = W_k x[I_k] / sqrt|I_k| + b_k + p_k  (overlapping sets allowed).
    Implemented as a batched matmul on gene sets padded to the largest set size (pads hit a zero column)."""
    def __init__(self, index_sets, d, input_dropout=0.0):
        super().__init__()
        K, Smax = len(index_sets), max(len(s) for s in index_sets)
        n_in = int(max(int(np.max(s)) for s in index_sets)) + 1
        pad = np.full((K, Smax), n_in, dtype=np.int64)            # n_in = index of the appended zero column
        mask = np.zeros((K, Smax, 1), np.float32)
        for k, s in enumerate(index_sets):
            pad[k, :len(s)] = s; mask[k, :len(s)] = 1.0 / np.sqrt(len(s))
        self.register_buffer("pad", torch.as_tensor(pad).reshape(-1))
        self.register_buffer("mask", torch.as_tensor(mask))
        self.K, self.S, self.d = K, Smax, d
        self.W = nn.Parameter(torch.randn(K, Smax, d) * 0.5)
        self.b = nn.Parameter(torch.zeros(K, d))
        self.pos = nn.Parameter(torch.randn(K, d) * 0.02)
        self.in_drop = nn.Dropout(input_dropout)

    def forward(self, x):
        x = self.in_drop(x)
        x = torch.cat([x, x.new_zeros(x.size(0), 1)], 1)
        xp = x[:, self.pad].view(x.size(0), self.K, self.S).transpose(0, 1)      # (K, B, S)
        h = torch.bmm(xp, self.W * self.mask).transpose(0, 1)                     # (B, K, d)
        return h + self.b + self.pos


class ClinicalTokenizer(nn.Module):
    """FT-Transformer tokenizer: one token PER VARIABLE (numeric: x*w_j+b_j ; categorical: embedding table)."""
    def __init__(self, n_num, cat_cards, d):
        super().__init__()
        self.n_num, self.n_cat = n_num, len(cat_cards)
        self.Wn = nn.Parameter(torch.randn(max(n_num, 1), d) * 0.5)
        self.bn = nn.Parameter(torch.zeros(max(n_num, 1), d))
        offs = np.concatenate([[0], np.cumsum(cat_cards)[:-1]]) if cat_cards else np.zeros(0)
        self.register_buffer("offs", torch.as_tensor(offs, dtype=torch.long))
        self.emb = nn.Embedding(max(int(sum(cat_cards)), 1), d)
        self.bc = nn.Parameter(torch.zeros(max(self.n_cat, 1), d))
        nn.init.normal_(self.emb.weight, std=0.5)

    def forward(self, xn, xc):
        toks = []
        if self.n_num:
            toks.append(xn.unsqueeze(-1) * self.Wn + self.bn)
        if self.n_cat:
            toks.append(self.emb(xc + self.offs) + self.bc)
        return torch.cat(toks, 1)


class ModalityEncoder(nn.Module):
    def __init__(self, tokenizer, d, out_dim, n_layers, heads, dropout, mixing=True):
        super().__init__()
        self.tok = tokenizer
        self.seq = TokenSequenceSummarizer(d, out_dim, n_layers, heads, dropout, mixing)

    def forward(self, *x):
        return self.seq(self.tok(*x))


# ============================================================================ SE-BioPath
class SEBioPath(nn.Module):
    """
    modalities  : subset of ('expr', 'alt', 'clin')
    fusion      : 'se' (cross-modal squeeze-excitation, eqs. 3-9) | 'concat' (no gate) | 'clin_skip' (SE + linear clinical skip)
    mixing      : True = Transformer self-attention across tokens ; False = per-token FFN only
    """
    def __init__(self, meta, d=32, n_layers=1, heads=4, dropout=0.2, input_dropout=0.1,
                 modalities=("expr", "alt", "clin"), fusion="se", mixing=True, se_reduction=4,
                 clin_encoder="ft", **_):
        super().__init__()
        self.modalities, self.fusion = tuple(modalities), fusion
        Fd = d
        enc = {}
        if "expr" in modalities:
            enc["expr"] = ModalityEncoder(PathwayTokenizer(meta["expr_sets"], d, input_dropout), d, Fd, n_layers, heads, dropout, mixing)
        if "alt" in modalities:
            enc["alt"] = ModalityEncoder(PathwayTokenizer(meta["alt_sets"], d, input_dropout), d, Fd, n_layers, heads, dropout, mixing)
        self.clin_encoder = clin_encoder
        if "clin" in modalities and clin_encoder == "linear":
            # simple linear clinical encoder: one affine map of the standardised / one-hot clinical vector
            enc["clin"] = nn.Sequential(nn.Linear(meta["n_onehot"], Fd), nn.GELU(), nn.Dropout(dropout))
        elif "clin" in modalities:
            enc["clin"] = ModalityEncoder(ClinicalTokenizer(meta["n_num"], meta["cat_cards"], d), d, Fd, n_layers, heads, dropout, mixing)
        self.enc = nn.ModuleDict(enc)
        self.proj = nn.ModuleDict({m: nn.Sequential(nn.Linear(Fd, Fd), nn.GELU()) for m in self.modalities})
        U = Fd * len(self.modalities)
        self.F = Fd
        if fusion in ("se", "clin_skip"):
            self.se = nn.Sequential(nn.Linear(U, max(U // se_reduction, 4)), nn.GELU(), nn.Linear(max(U // se_reduction, 4), U))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(U, Fd), nn.GELU(), nn.Dropout(dropout), nn.Linear(Fd, 1))
        if fusion == "clin_skip":
            self.clin_lin = nn.Linear(meta["n_onehot"], 1)

    def forward(self, b, return_extras=False):
        zs, alphas = [], {}
        for m in self.modalities:
            if m == "clin" and self.clin_encoder == "linear":
                z, a = self.enc[m](b["onehot"]), None
            elif m == "clin":
                z, a = self.enc[m](b["num"], b["cat"])
            else:
                z, a = self.enc[m](b[m])
            zs.append(self.proj[m](z)); alphas[m] = a
        u = torch.cat(zs, 1)
        g = None
        if self.fusion in ("se", "clin_skip"):
            g = torch.sigmoid(self.se(u))
            fused = u * g
        else:
            fused = u
        r = self.head(fused).squeeze(-1)
        if self.fusion == "clin_skip":
            r = r + self.clin_lin(b["onehot"]).squeeze(-1)
        if not return_extras:
            return r
        ex = dict(alpha=alphas, u=u.detach())
        if g is not None:
            gs = g.detach().view(g.size(0), len(self.modalities), self.F)
            ua = (u.detach() * g.detach()).abs().view(g.size(0), len(self.modalities), self.F)
            ex["gate_mean"] = gs.mean(-1)                               # (B, M) mean gate per modality slice
            ex["gate_pct"] = 100 * gs.mean(-1) / gs.mean(-1).sum(1, keepdim=True)
            ex["energy_pct"] = 100 * ua.sum(-1) / ua.sum((1, 2)).unsqueeze(1)   # share of |u ⊙ g| (actual signal)
        ex["self_attn"] = {m: self.enc[m].seq.self_attention() for m in self.modalities if hasattr(self.enc[m], "seq")}
        return r, ex


# ============================================================================ baselines (neural)
class UnweightedMultimodalTransformer(nn.Module):
    """All clinical + pathway tokens in ONE sequence (modality embeddings + CLS), no SE gate."""
    def __init__(self, meta, d=32, n_layers=2, heads=4, dropout=0.2, input_dropout=0.1, **_):
        super().__init__()
        self.te = PathwayTokenizer(meta["expr_sets"], d, input_dropout)
        self.ta = PathwayTokenizer(meta["alt_sets"], d, input_dropout)
        self.tc = ClinicalTokenizer(meta["n_num"], meta["cat_cards"], d)
        self.mod = nn.Parameter(torch.randn(3, d) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, b, return_extras=False):
        h = torch.cat([self.cls.expand(b["expr"].size(0), -1, -1), self.te(b["expr"]) + self.mod[0],
                       self.ta(b["alt"]) + self.mod[1], self.tc(b["num"], b["cat"]) + self.mod[2]], 1)
        for blk in self.blocks:
            h = blk(h)
        r = self.head(self.ln(h[:, 0])).squeeze(-1)
        return (r, {}) if return_extras else r


class DeepSurvConcat(nn.Module):
    """Early-concatenation DeepSurv: [expr z-scores | alterations | clinical one-hot] -> 2-layer MLP (BN, ReLU, Dropout .5)."""
    def __init__(self, meta, hidden=128, dropout=0.5, **_):
        super().__init__()
        D = meta["n_expr"] + meta["n_alt"] + meta["n_onehot"]
        self.net = nn.Sequential(nn.Dropout(0.2), nn.Linear(D, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden // 2, 1))

    def forward(self, b, return_extras=False):
        r = self.net(torch.cat([b["expr"], b["alt"], b["onehot"]], 1)).squeeze(-1)
        return (r, {}) if return_extras else r


class MaskedLinear(nn.Module):
    def __init__(self, index_sets, n_in, units_per_set=2):
        super().__init__()
        K = len(index_sets)
        mask = torch.zeros(K * units_per_set, n_in)
        for k, s in enumerate(index_sets):
            mask[k * units_per_set:(k + 1) * units_per_set, s] = 1
        self.register_buffer("mask", mask)
        self.lin = nn.Linear(n_in, K * units_per_set)
        with torch.no_grad():
            self.lin.weight.mul_(mask / mask.sum(1, keepdim=True).clamp(min=1).sqrt())

    def forward(self, x):
        return F_.linear(x, self.lin.weight * self.mask, self.lin.bias)


class PathwaySparseNet(nn.Module):
    """Constrained-topology baseline (P-NET / Cox-PASNet style): gene -> pathway hard-coded sparse layer."""
    def __init__(self, meta, hidden=64, dropout=0.3, input_dropout=0.1, **_):
        super().__init__()
        self.me = MaskedLinear(meta["expr_sets"], meta["n_expr"])
        self.ma = MaskedLinear(meta["alt_sets"], meta["n_alt"])
        D = self.me.lin.out_features + self.ma.lin.out_features + meta["n_onehot"]
        self.drop_in = nn.Dropout(input_dropout)
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(D, hidden), nn.Tanh(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, b, return_extras=False):
        h = torch.cat([torch.tanh(self.me(self.drop_in(b["expr"]))), torch.tanh(self.ma(b["alt"])), b["onehot"]], 1)
        r = self.net(h).squeeze(-1)
        return (r, {}) if return_extras else r


MODELS = {"sebiopath": SEBioPath, "unweighted_transformer": UnweightedMultimodalTransformer,
          "deepsurv_concat": DeepSurvConcat, "pathway_sparse": PathwaySparseNet}


# ============================================================================ losses
def cox_loss(risk, time, event):
    """Negative Cox partial log-likelihood (Breslow ties), averaged over events."""
    order = torch.argsort(time, descending=True)
    r, e = risk[order], event[order]
    lse = torch.logcumsumexp(r, 0)
    n_ev = e.sum().clamp(min=1.0)
    return -((r - lse) * e).sum() / n_ev


def rank_margin_loss(risk, time, event, margin=0.1):
    """Mean hinge loss over comparable pairs (t_i < t_j, delta_i = 1): max(0, m - (r_i - r_j))."""
    comp = (time.unsqueeze(1) < time.unsqueeze(0)) & (event.unsqueeze(1) > 0)
    if comp.sum() == 0:
        return risk.sum() * 0
    diff = risk.unsqueeze(1) - risk.unsqueeze(0)
    return F_.relu(margin - diff)[comp].mean()


def hybrid_loss(risk, time, event, rank_weight=0.5, margin=0.1):
    """L = L_Cox + lambda * L_rank   (lambda = rank_weight, m = margin)."""
    l = cox_loss(risk, time, event)
    if rank_weight > 0:
        l = l + rank_weight * rank_margin_loss(risk, time, event, margin)
    return l


# ============================================================================ extension variants (pre-specified V1-V3)
class SEBioPathCond(SEBioPath):
    """
    SE-BioPath with conditioned pathway tokens and an optional clinical offset.
      cond_clin  (V1): the clinical embedding z_c produces FiLM parameters (gamma, beta in R^d) and one weight per
                       pathway token (2*sigmoid, centred on 1) that modulate the expression / alteration tokens
                       before the Transformer -> "which pathways matter given the clinical context".
      offset     (V1): risk = clinical Cox linear predictor (fitted on the training fold) + omics residual;
                       the last layer of the risk head starts at zero, so training starts from the clinical model.
      cond_cohort(V2): a cohort embedding produces FiLM parameters for the tokens (cancer-type adapters).
    """
    def __init__(self, meta, d=32, cond_clin=False, cond_cohort=False, offset=False, n_cohorts=12, **kw):
        super().__init__(meta, d=d, **kw)
        self.cond_clin, self.cond_cohort, self.use_offset = cond_clin, cond_cohort, offset
        self.n_cohorts = n_cohorts
        cdim = (self.F if cond_clin else 0) + (8 if cond_cohort else 0)
        if cond_cohort:
            self.cohort_emb = nn.Embedding(n_cohorts, 8)
        self.film = nn.ModuleDict()
        self.tokw = nn.ModuleDict()
        for m in ("expr", "alt"):
            if m in self.modalities and cdim > 0:
                K = len(meta["expr_sets"] if m == "expr" else meta["alt_sets"])
                self.film[m] = nn.Linear(cdim, 2 * d)
                nn.init.zeros_(self.film[m].weight); nn.init.zeros_(self.film[m].bias)
                if cond_clin:
                    self.tokw[m] = nn.Linear(cdim, K)
                    nn.init.zeros_(self.tokw[m].weight); nn.init.zeros_(self.tokw[m].bias)
        if offset:
            nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        self.last_tokw = {}

    def forward(self, b, return_extras=False):
        zc = None
        if "clin" in self.modalities:
            zc = self.enc["clin"](b["onehot"]) if self.clin_encoder == "linear" else self.enc["clin"](b["num"], b["cat"])[0]
        conds = []
        if self.cond_clin:
            conds.append(zc)
        if self.cond_cohort:
            conds.append(self.cohort_emb(b["strata"].long()))
        cond = torch.cat(conds, 1) if conds else None
        zs, alphas = [], {}
        for m in self.modalities:
            if m == "clin":
                z, a = zc, None
            else:
                h0 = self.enc[m].tok(b[m])
                if cond is not None and m in self.film:
                    gam, bet = self.film[m](cond).chunk(2, dim=1)
                    h0 = h0 * (1 + gam.unsqueeze(1)) + bet.unsqueeze(1)
                    if m in self.tokw:
                        w = 2 * torch.sigmoid(self.tokw[m](cond))            # (B, K), = 1 at initialisation
                        self.last_tokw[m] = w.detach()
                        h0 = h0 * w.unsqueeze(-1)
                z, a = self.enc[m].seq(h0)
            zs.append(self.proj[m](z)); alphas[m] = a
        u = torch.cat(zs, 1)
        g = torch.sigmoid(self.se(u)) if self.fusion in ("se", "clin_skip") else None
        fused = u * g if g is not None else u
        r = self.head(fused).squeeze(-1)
        if self.use_offset:
            r = r + b["offset"]
        if not return_extras:
            return r
        ex = dict(alpha=alphas)
        if g is not None:
            gs = g.detach().view(g.size(0), len(self.modalities), self.F)
            ua = (u.detach() * g.detach()).abs().view(g.size(0), len(self.modalities), self.F)
            ex["gate_pct"] = 100 * gs.mean(-1) / gs.mean(-1).sum(1, keepdim=True)
            ex["energy_pct"] = 100 * ua.sum(-1) / ua.sum((1, 2)).unsqueeze(1)
        ex["token_weights"] = dict(self.last_tokw)
        return r, ex


MODELS["sebiopath_cond"] = SEBioPathCond
