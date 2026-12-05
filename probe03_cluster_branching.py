#!/usr/bin/env python3
"""
probe03_cluster_branching.py —— 直接测账本单价 lambda。

原文依据：
  - 接触图定义（02-cell-expansion.tex:29-33）：
        边 ij  <=>  min_{0<=u<=delta} |X_i(u)-X_j(u)| <= eps
    实现上等价于「把层内每个子步的接触图取并集」，**不是快照**。
  - 单价（06-closure.tex:122-130）：
        lambda = C * b * sqrt(L),  b = T/L
        =>  lambda = C * sqrt(T*b)  =>  lambda ∝ sqrt(b)

要测的：团块尺寸分布的分支比是否
  (a) < 1（展开在计算上有收敛余量），
  (b) 按 sqrt(b) 随层宽增长。

lambda 的估计量：f_p = 处于 size=p 团块中的粒子比例，lambda_p = f_{p+1}/f_p。
若分布是几何的，lambda_p 在中等 p 上应近似常数，那个常数就是 lambda。
"""

import json
import sys
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from probe01_generation_excess import RC, wca_force

DT = 0.002
CHECK_EVERY = 5                 # 每 5 步取一次接触图（0.01 时间单位，远细于碰撞时标 ~0.5）
DMIN = 1.0


def init_gas(N, L, T0=1.0, seed=0):
    rng = np.random.default_rng(seed)
    ncand = int(6 * N)
    cand = rng.random((ncand, 2)) * L
    tree = cKDTree(cand, boxsize=L)
    adj = defaultdict(list)
    for a, b in tree.query_pairs(DMIN, output_type="ndarray"):
        adj[a].append(b)
        adj[b].append(a)
    banned = np.zeros(ncand, dtype=bool)
    acc = []
    for i in range(ncand):
        if banned[i]:
            continue
        acc.append(i)
        for nb in adj[i]:
            banned[nb] = True
        if len(acc) == N:
            break
    if len(acc) < N:
        raise RuntimeError(f"place failed {len(acc)}/{N}")
    pos = cand[acc].copy()
    vel = rng.normal(scale=np.sqrt(T0), size=(N, 2))
    vel -= vel.mean(0)
    vel *= np.sqrt(2.0 * T0 / (vel * vel).mean())
    return pos, vel


def snapshot_pairs(pos, L):
    p = cKDTree(pos, boxsize=L).query_pairs(RC, output_type="ndarray")
    return p


def sizes_from_edges(edges, N):
    """从边集（去重、已排序的元组）求连通分量尺寸。"""
    if not edges:
        return np.ones(N, dtype=int)
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    e = np.array(list(edges))
    r = np.concatenate([e[:, 0], e[:, 1]])
    c = np.concatenate([e[:, 1], e[:, 0]])
    g = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(N, N))
    _, lab = connected_components(g, directed=False)
    return np.bincount(lab)


def run(rho, b_list, N=2000, n_steps=20000, seed=0, T0=1.0):
    L = float(np.sqrt(N / rho))
    pos, vel = init_gas(N, L, T0, seed)
    f, pe = wca_force(pos, L)
    e0 = 0.5 * np.sum(vel * vel) + pe

    nb = {b: int(round(b / (DT * CHECK_EVERY))) for b in b_list}
    unions = {b: set() for b in b_list}
    hist = {b: defaultdict(int) for b in b_list}
    ncell = {b: 0 for b in b_list}
    cnt = {b: 0 for b in b_list}

    step = 0
    while step < n_steps:
        vel += 0.5 * DT * f
        pos = (pos + DT * vel) % L
        f, pe = wca_force(pos, L)
        vel += 0.5 * DT * f
        step += 1

        if step % CHECK_EVERY == 0:
            pr = snapshot_pairs(pos, L)
            ent = set(map(tuple, np.sort(pr, axis=1))) if len(pr) else set()
            for b in b_list:
                unions[b] |= ent
                cnt[b] += 1
                if cnt[b] >= nb[b]:
                    sz = sizes_from_edges(unions[b], N)
                    for s in sz:
                        hist[b][int(s)] += 1
                    ncell[b] += 1
                    unions[b] = set()
                    cnt[b] = 0

    e_now = 0.5 * np.sum(vel * vel) + wca_force(pos, L)[1]
    return dict(rho=rho, L=L, N=N, steps=step, dE=float(abs(e_now - e0) / abs(e0)),
                hist={b: dict(hist[b]) for b in b_list},
                ncell=ncell, nb_step=nb)


def lambda_from(hist, N):
    """f_p = 处于 size=p 团块中的粒子比例；返回 lambda_p = f_{p+1}/f_p。"""
    tot = sum(p * c for p, c in hist.items())
    f = {p: p * c / tot for p, c in hist.items()}
    return f


if __name__ == "__main__":
    dens = [float(x) for x in sys.argv[1:]] or [0.05, 0.15, 0.30]
    bl = [0.02, 0.04, 0.08, 0.16, 0.32, 0.64]
    out = []
    for rho in dens:
        r = run(rho, bl)
        out.append(r)
        print(f"rho={rho:.3f} dE={r['dE']:.2e} cells={r['ncell']}")
        print(f"  {'b':>6} " + "".join(f"{'lam_'+str(p):>9}" for p in (2, 3, 4, 5))
              + f"{'lam_typ':>9}{'lam/sqrt(b)':>13}")
        for b in bl:
            f = lambda_from(r["hist"][b], r["N"])
            lams = []
            row = f"{b:>6.2f} "
            for p in (2, 3, 4, 5):
                if f.get(p, 0) > 1e-7 and f.get(p + 1, 0) > 0:
                    lm = f[p + 1] / f[p]
                    lams.append(lm)
                    row += f"{lm:>9.4f}"
                else:
                    row += f"{'--':>9}"
            typ = float(np.median(lams)) if lams else float("nan")
            row += f"{typ:>9.4f}{typ/np.sqrt(b):>13.4f}"
            print(row)
            r.setdefault("lam", {})[b] = typ
        print()
    json.dump(out, open("runs/probe03_branching.json", "w"), indent=2)
    print("-> runs/probe03_branching.json")
