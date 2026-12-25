"""Vectorised SurvPath: the per-pathway SNN encoders of the official model (Linear->ELU->AlphaDropout, twice)
are packed into two batched matmuls over zero-padded inputs. With dropout off the output is identical to the
official forward (checked in __main__); parameters are initialised from the official modules."""
import os
import torch, torch.nn as nn, torch.nn.functional as F


class FastSurvPath(nn.Module):
    def __init__(self, base):
        super().__init__()
        sizes = [blk[0][0].in_features for blk in base.sig_networks]
        self.P, self.maxin, self.h = len(sizes), max(sizes), base.sig_networks[0][0][0].out_features
        W1 = torch.zeros(self.P, self.maxin, self.h); b1 = torch.zeros(self.P, 1, self.h)
        W2 = torch.zeros(self.P, self.h, self.h); b2 = torch.zeros(self.P, 1, self.h)
        for k, blk in enumerate(base.sig_networks):
            l1, l2 = blk[0][0], blk[1][0]
            W1[k, :sizes[k]] = l1.weight.data.T; b1[k, 0] = l1.bias.data
            W2[k] = l2.weight.data.T; b2[k, 0] = l2.bias.data
        self.W1, self.b1, self.W2, self.b2 = map(nn.Parameter, (W1, b1, W2, b2))
        self.register_buffer("mask", torch.cat([torch.ones(s) for s in sizes]).new_zeros(0))
        self.sizes = sizes
        self.drop = nn.AlphaDropout(0.25)
        self.base = base
        del base.sig_networks                       # replaced by the packed parameters

    def omic_tokens(self, xs):                      # xs: list of 1-D tensors (one per pathway)
        X = torch.zeros(self.P, 1, self.maxin)
        for k, x in enumerate(xs):
            X[k, 0, :x.numel()] = x
        h = self.drop(F.elu(torch.bmm(X, self.W1) + self.b1))
        h = self.drop(F.elu(torch.bmm(h, self.W2) + self.b2))
        return h[:, 0, :]                           # (P, 256)

    def forward(self, x_path, omics):
        b = self.base
        tokens = torch.cat([self.omic_tokens(omics).unsqueeze(0), b.wsi_projection_net(x_path)], dim=1)
        mm = b.layer_norm(b.feed_forward(b.cross_attender(x=tokens, mask=None, return_attention=False)))
        emb = torch.cat([mm[:, :b.num_pathways].mean(1), mm[:, b.num_pathways:].mean(1)], dim=1)
        return b.to_logits(emb)


if __name__ == "__main__":
    import sys, time, copy
    sys.path.insert(0, os.path.join(os.environ.get("EXT_CODE", "../ext_code"), "sp"))
    from models.model_SurvPath import SurvPath
    torch.manual_seed(0)
    sizes = [196, 188, 71, 41]
    m = SurvPath(omic_sizes=sizes, wsi_embedding_dim=768, num_classes=4, wsi_projection_dim=256).eval()
    xs = [torch.randn(s) for s in sizes]; bag = torch.randn(1, 3, 768)
    ref = m(x_path=bag, **{f"x_omic{k+1}": x for k, x in enumerate(xs)}, return_attn=False)
    f = FastSurvPath(copy.deepcopy(m)).eval()
    out = f(bag, xs)
    print("max |diff| =", (ref - out).abs().max().item())
