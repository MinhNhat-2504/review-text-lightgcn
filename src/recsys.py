"""Models, training and full-ranking evaluation.

All trained models share one BPR training loop. A model returns final user
and item embedding matrices; the score is their inner product.

  mf          BPR-MF (LightGCN with zero propagation layers)
  lightgcn    LightGCN, K=3, layer-mean readout
  text_bpr    text-only: item = W t_i, user = free embedding (no item IDs)
  lgn_early   LightGCN whose item ego embedding is v_i + W t_i
              (text enters before propagation)
  lgn_late    LightGCN followed by the fusion MLP of the original pipeline:
              item = MLP([e_i ; t_i]) (Linear 448-256, ReLU, Dropout .2,
              Linear 256-64), trained end-to-end with BPR
Untrained scorers: pop (train popularity), text_knn (cosine between the
mean text vector of the user's train items and each item's text vector).
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def norm_adj(n_users, n_items, u, i, device):
    """Symmetric normalized bipartite adjacency D^-1/2 A D^-1/2 (sparse CSR)."""
    n = n_users + n_items
    r = np.concatenate([u, i + n_users])
    c = np.concatenate([i + n_users, u])
    deg = np.bincount(r, minlength=n).astype(np.float32)
    d = np.power(np.maximum(deg, 1), -0.5)
    v = d[r] * d[c]
    A = torch.sparse_coo_tensor(np.vstack([r, c]), v, (n, n)).coalesce()
    return A.to_sparse_csr().to(device)


class SymSpMM(torch.autograd.Function):
    """y = A x for a symmetric sparse A; backward is A g (avoids a slow CSR transpose)."""

    @staticmethod
    def forward(ctx, A, x):
        ctx.A = A
        return torch.sparse.mm(A, x)

    @staticmethod
    def backward(ctx, g):
        return None, torch.sparse.mm(ctx.A, g)


class GraphRec(nn.Module):
    def __init__(self, kind, n_users, n_items, A, text=None, dim=64, layers=3):
        super().__init__()
        self.kind, self.nu, self.ni, self.A = kind, n_users, n_items, A
        self.layers = 0 if kind in ("mf", "text_bpr") else layers
        self.user = nn.Embedding(n_users, dim)
        nn.init.normal_(self.user.weight, std=0.1)
        if kind != "text_bpr":
            self.item = nn.Embedding(n_items, dim)
            nn.init.normal_(self.item.weight, std=0.1)
        if text is not None:
            self.register_buffer("text", text)
        if kind in ("text_bpr", "lgn_early"):
            self.proj = nn.Linear(text.shape[1], dim, bias=False)
            nn.init.normal_(self.proj.weight, std=0.1 / np.sqrt(text.shape[1]) * 8)
        if kind == "lgn_late":
            self.fuse = nn.Sequential(nn.Linear(dim + text.shape[1], 256), nn.ReLU(),
                                      nn.Dropout(0.2), nn.Linear(256, dim))

    def ego_items(self):
        if self.kind == "text_bpr":
            return self.proj(self.text)
        if self.kind == "lgn_early":
            return self.item.weight + self.proj(self.text)
        return self.item.weight

    def forward(self):
        x = torch.cat([self.user.weight, self.ego_items()], 0)
        if self.layers:
            out = [x]
            for _ in range(self.layers):
                x = SymSpMM.apply(self.A, x)
                out.append(x)
            x = torch.stack(out, 0).mean(0)
        U, I = x[: self.nu], x[self.nu:]
        if self.kind == "lgn_late":
            I = self.fuse(torch.cat([I, self.text], 1))
        return U, I

    def reg_params(self, u, i, j, I_final=None):
        """L2 targets for the batch: the user ego embedding and the item ego
        embedding the model actually feeds to propagation (v_i, W t_i or
        v_i + W t_i); for late fusion also the fused item output."""
        ps = [self.user.weight[u]]
        for idx in (i, j):
            if self.kind == "text_bpr":
                ps.append(self.proj(self.text[idx]))
            elif self.kind == "lgn_early":
                ps.append(self.item.weight[idx] + self.proj(self.text[idx]))
            else:
                ps.append(self.item.weight[idx])
            if self.kind == "lgn_late" and I_final is not None:
                ps.append(I_final[idx])
        return ps


def sample_negatives(u, n_items, pos_keys, rng):
    """Uniform negatives with rejection of observed train pairs (pos_keys sorted)."""
    u = u.astype(np.int64)
    j = rng.integers(0, n_items, size=len(u))
    todo = np.arange(len(u))
    for _ in range(20):
        q = u[todo] * n_items + j[todo]
        p = np.minimum(np.searchsorted(pos_keys, q), len(pos_keys) - 1)
        bad = todo[pos_keys[p] == q]
        if not len(bad):
            break
        j[bad] = rng.integers(0, n_items, size=len(bad))
        todo = bad
    return j


@torch.no_grad()
def topk_scores(U, I, users, mask_csr, k, batch=2048, extra=None):
    """Top-k item ids for `users`, excluding items in mask_csr rows."""
    tops = []
    indptr, indices = mask_csr
    for s in range(0, len(users), batch):
        ub = users[s: s + batch]
        sc = U[ub] @ I.T if extra is None else extra(ub)
        starts, cnt = indptr[ub], indptr[ub + 1] - indptr[ub]
        if cnt.sum():
            rows = np.repeat(np.arange(len(ub)), cnt)
            offs = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            cols = indices[np.repeat(starts, cnt) + offs]
            sc[torch.as_tensor(rows, device=sc.device), torch.as_tensor(cols, device=sc.device)] = -torch.inf
        tops.append(torch.topk(sc, k, dim=1).indices.cpu().numpy())
    return np.concatenate(tops, 0) if tops else np.zeros((0, k), np.int64)


def to_csr(n_users, u, i):
    order = np.lexsort((i, u))
    u, i = u[order], i[order]
    indptr = np.zeros(n_users + 1, np.int64)
    np.add.at(indptr, u + 1, 1)
    return np.cumsum(indptr), i


def metrics_from_topk(top, truth_csr, users, ks=(10, 20)):
    """Per-user Recall@k, NDCG@k, HR@k, Precision@k."""
    indptr, indices = truth_csr
    users = np.asarray(users)
    big = np.int64(indices.max() + 1 if len(indices) else 1)
    big = max(big, np.int64(top.max() + 1))
    n_gt = indptr[users + 1] - indptr[users]
    keys_truth = np.repeat(np.arange(len(users)), n_gt).astype(np.int64) * big + \
        indices[np.repeat(indptr[users], n_gt) + np.arange(n_gt.sum()) - np.repeat(np.cumsum(n_gt) - n_gt, n_gt)]
    keys_top = np.arange(len(users))[:, None].astype(np.int64) * big + top.astype(np.int64)
    hit = np.isin(keys_top, keys_truth)
    disc = 1.0 / np.log2(np.arange(2, max(ks) + 2))
    cdisc = np.concatenate([[0.0], np.cumsum(disc)])
    res = {}
    for k in ks:
        h = hit[:, :k]
        nh = h.sum(1)
        res[f"recall@{k}"] = nh / n_gt
        res[f"precision@{k}"] = nh / k
        res[f"hr@{k}"] = (nh > 0).astype(float)
        res[f"ndcg@{k}"] = (h * disc[:k]).sum(1) / cdisc[np.minimum(n_gt, k)]
    return res


def train_model(kind, data, text=None, seed=0, dim=64, layers=3, lr=5e-3, reg=1e-4,
                batch=8192, max_epochs=200, eval_every=5, patience=5, device="cuda", log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    nu, ni = data["n_users"], data["n_items"]
    tu, ti = data["train_u"], data["train_i"]
    pos_keys = np.sort(tu.astype(np.int64) * ni + ti)
    t = None if text is None else torch.as_tensor(text, device=device)
    model = GraphRec(kind, nu, ni, data["A"], t, dim, layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, bad, best_ep = -1.0, None, 0, 0
    t0 = time.time()
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(len(tu))
        neg = sample_negatives(tu[perm], ni, pos_keys, rng)
        tot = 0.0
        for s in range(0, len(perm), batch):
            idx = perm[s: s + batch]
            u = torch.as_tensor(tu[idx], device=device)
            i = torch.as_tensor(ti[idx], device=device)
            j = torch.as_tensor(neg[s: s + batch], device=device)
            U, I = model()
            x = (U[u] * I[i]).sum(1) - (U[u] * I[j]).sum(1)
            loss = F.softplus(-x).mean()
            l2 = sum(p.pow(2).sum() for p in model.reg_params(u, i, j, I)) / (2 * len(idx))
            loss = loss + reg * l2
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if ep % eval_every == 0:
            model.eval()
            with torch.no_grad():
                U, I = model()
            top = topk_scores(U, I, data["val_users"], data["mask_val"], 20)
            m = metrics_from_topk(top, data["val_truth"], data["val_users"])
            score = m["recall@20"].mean()
            log(f"  [{kind} s{seed}] ep {ep:3d} loss {tot/len(tu):.4f} val R@20 {score:.4f} "
                f"N@20 {m['ndcg@20'].mean():.4f} ({time.time()-t0:.0f}s)")
            if score > best:
                best, bad, best_ep = score, 0, ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        U, I = model()
    return U, I, {"best_val_recall20": best, "best_epoch": best_ep, "train_time_s": time.time() - t0}
