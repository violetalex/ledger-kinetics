#!/usr/bin/env python3
"""
probe04_accumulated_history.py —— 桥接的决定性测量。

probe03 测的是**单层**团块尺寸。但账本里的 p 是**整段 [0,T] 上传递闭包**的标签数：
粒子在层 1 碰 A，在层 2 碰 B，B 在层 3 碰 C …… p 一路累积。

这两件事完全不同，而桥接能不能闭合全看这个。

做法：在一个窗口 [0,T] 上把接触边**累积**（不是每层重置），
在若干 T 处求连通分量，看
  (a) 尺寸分布是否仍是几何的，
  (b) 分支比 lambda 随 T 怎么变，
  (c) 是否出现巨型分量（渗流）—— 若渗流，p ~ N，截断根本无从谈起。

判词：
  lambda 保持 <1 且不渗流  -> 桥接成立，p 就是团块尺寸，误差 ~ lambda^p
  出现渗流 / lambda -> 1    -> 朴素桥接**不成立**，必须靠 centering 才可能压住
"""

import json
import sys
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from probe01_generation_excess import RC, wca_force

DT = 0.002
CHECK_EVERY = 5
DMIN = 1.0


def init_gas(N, L, T0=1.0, seed=0):
    rng = np.random.default_rng(seed)
    ncand = int(6 * N)
    cand = rng.random((ncand, 2)) * L
    adj = defaultdict(list)
    for a, b in cKDTree(cand, boxsize=L).query_pairs(DMIN, output_type="ndarray"):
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
    pos = cand[acc].copy()
    vel = rng.normal(scale=np.sqrt(T0), size=(N, 2))
    vel -= vel.mean(0)
    vel *= np.sqrt(2.0 * T0 / (vel * vel).mean())
    return pos, vel


def comp_sizes(edges, N):
    if not edges:
        return np.ones(N, dtype=int)
    e = np.array(list(edges))
    r = np.concatenate([e[:, 0], e[:, 1]])
    c = np.concatenate([e[:, 1], e[:, 0]])
    g = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(N, N))
    _, lab = connected_components(g, directed=False)
    return np.bincount(lab)


def run(rho, checkpoints, N=2000, seed=0, T0=1.0):
    T_end = max(checkpoints)
    n_steps = int(round(T_end / DT))
    L = float(np.sqrt(N / rho))
    pos, vel = init_gas(N, L, T0, seed)
    f, pe = wca_force(pos, L)
    e0 = 0.5 * np.sum(vel * vel) + pe

    edges = set()
    cp_set = sorted(checkpoints)
    res = {}
    step = 0
    while step < n_steps:
        vel += 0.5 * DT * f
        pos = (pos + DT * vel) % L
        f, pe = wca_force(pos, L)
        vel += 0.5 * DT * f
        step += 1

        if step % CHECK_EVERY == 0:
            pr = cKDTree(pos, boxsize=L).query_pairs(RC, output_type="ndarray")
            if len(pr):
                edges |= set(map(tuple, np.sort(pr, axis=1)))

        t = step * DT
        while cp_set and t >= cp_set[0] - 1e-12:
            T = cp_set.pop(0)
            sz = comp_sizes(edges, N)
            res[T] = sz
            edges = set()          # 每个 checkpoint 是独立窗口，重新累积

    e_now = 0.5 * np.sum(vel * vel) + wca_force(pos, L)[1]
    return dict(rho=rho, N=N, dE=float(abs(e_now - e0) / abs(e0)), sizes=res)


def lam_of(sz, N):
    tot = int(sz.sum())
    f = defaultdict(float)
    for s in sz:
        f[int(s)] += int(s) / tot
    lams = {}
    for p in range(2, 8):
        if f.get(p, 0) > 1e-6 and f.get(p + 1, 0) > 0:
            lams[p] = f[p + 1] / f[p]
    giant = float(sz[sz > N / 2].sum()) / N
    return f, lams, giant


if __name__ == "__main__":
    dens = [float(x) for x in sys.argv[1:]] or [0.05, 0.15]
    cps = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    out = []
    for rho in dens:
        r = run(rho, cps)
        out.append(dict(rho=rho, dE=r["dE"]))
        print(f"\nrho={rho}  dE={r['dE']:.2e}")
        print(f"  {'T':>6} {'<p>':>8} {'p99':>5} {'giant':>7} {'lam_typ':>9} {'maxp':>6}")
        for T in cps:
            sz = r["sizes"][T]
            f, lams, giant = lam_of(sz, r["N"])
            mean_p = float((sz * sz).sum() / sz.sum())      # 粒子加权平均团块尺寸
            p99 = float(np.percentile(np.repeat(sz, sz), 99))
            typ = float(np.median(list(lams.values()))) if lams else float("nan")
            print(f"  {T:>6.1f} {mean_p:>8.2f} {p99:>5.0f} {giant:>7.3f} {typ:>9.4f} {int(sz.max()):>6d}")
    json.dump(out, open("runs/probe04_accumulated.json", "w"), indent=2)
    print("\n-> runs/probe04_accumulated.json")
