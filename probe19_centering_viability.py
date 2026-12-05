#!/usr/bin/env python3
"""
probe19_centering_viability.py —— 新范式的决定性第一步

论文的核心机制声明：
  原始接触团块会渗流（probe04 已证），但**中心化之后**（减掉因子化/独立部分），
  剩下的**连通关联**不渗流、保持有界。这是「携带关联」范式可行的前提。

操作化：
  - 原始团块：接触图连通分量尺寸 → 应渗流（~N）
  - 连通关联：对关联 g(r)-1 的积分  χ = ∫(g(r)-1) dV  → 应有界 O(1)
    （χ 就是等温压缩率的无量纲关联强度，短程势下必有界）

同一 LJ 系统、同一时刻，两个量对比：
  原始团块尺寸 vs 连通关联强度。
  若团块→N 而 χ 保持 O(1)，则「中心化」成立，新范式有戏。
  若 χ 也发散，则新范式死。

密度取 probe04 渗流区间（ρ=0.4~0.6，rc=2.5）。
"""

import numpy as np
from collections import defaultdict
from scipy.spatial import cKDTree
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
import probe14_lj as P

DT = 0.002
RC = 2.5


def raw_cluster_sizes(pos, L):
    pr = cKDTree(pos, boxsize=L).query_pairs(RC, output_type="ndarray")
    N = len(pos)
    if len(pr) == 0:
        return np.ones(N)
    i, j = pr[:, 0], pr[:, 1]
    r = np.concatenate([i, j])
    c = np.concatenate([j, i])
    g = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(N, N))
    _, lab = connected_components(g, directed=False)
    return np.bincount(lab)


def pair_corr_integral(pos, L, nbins=60, rmax=8.0):
    """χ = ∫(g(r)-1) dV，用直方图估 g(r)。"""
    N = len(pos)
    tree = cKDTree(pos, boxsize=L)
    pr = tree.query_pairs(rmax, output_type="ndarray")
    d = pos[pr[:, 0]] - pos[pr[:, 1]]
    d -= L * np.round(d / L)
    r = np.hypot(d[:, 0], d[:, 1])
    hist, edges = np.histogram(r, bins=nbins, range=(0, rmax))
    # g(r) = (对计数) / (均匀背景对计数)
    area = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    rho = N / L ** 2
    expected = 0.5 * N * rho * area          # 平均对数的期望（2D）
    g = hist / np.maximum(expected, 1e-9)
    chi = np.sum((g - 1.0) * (2 * np.pi * (edges[1:] + edges[:-1]) / 2 * (edges[1] - edges[0])))
    return chi, g


def main():
    for rho in (0.20, 0.40, 0.60):
        N = 900
        L = float(np.sqrt(N / rho))
        rng = np.random.default_rng(7)
        nc = 10 * N
        cand = rng.random((nc, 2)) * L
        adj = defaultdict(list)
        for a, b in cKDTree(cand, boxsize=L).query_pairs(1.3, output_type="ndarray"):
            adj[a].append(b)
            adj[b].append(a)
        ban = np.zeros(nc, bool)
        acc = []
        for i in range(nc):
            if ban[i]:
                continue
            acc.append(i)
            for nb in adj[i]:
                ban[nb] = True
            if len(acc) == N:
                break
        pos = cand[acc].copy()
        N = len(pos)
        vel = rng.normal(size=(N, 2))
        vel -= vel.mean(0)
        f, pe = P.lj_force(pos, L)
        for s in range(1500):
            vel += 0.5 * DT * f
            pos = (pos + DT * vel) % L
            f, pe = P.lj_force(pos, L)
            vel += 0.5 * DT * f

        # 原始团块 vs 连通关联
        sz = raw_cluster_sizes(pos, L)
        mean_cluster = float((sz * sz).sum() / sz.sum())   # 粒子加权平均团块尺寸
        max_cluster = int(sz.max())
        chi, g = pair_corr_integral(pos, L)
        print(f"rho={rho:.2f}: 原始团块 <size>={mean_cluster:>7.1f} max={max_cluster:>5d} | "
              f"连通关联 χ=∫(g-1)dV={chi:>+.3f}")
    print("\n判据：原始团块随 ρ 增长(渗流)，而 χ 保持 O(1) 有界 => 中心化成立")


if __name__ == "__main__":
    main()
