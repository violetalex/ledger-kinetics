#!/usr/bin/env python3
"""
probe32_electrolyte.py —— 方向②：对称电解液的离子配对（超越平均场）

物理核心：对称电解液（等量 ± 电荷）里，Poisson-Boltzmann 平均场**恒等于零**
（电荷中性 ⇒ 无平均场）。所以 g(r)=1 是平均场预言，而真实的离子配对
（g_+- > 1，异号吸引成对）全部来自**关联**——这正是「超越平均场」的问题。

本脚本：2D Yukawa（屏蔽库仑）对称电解液，MD 平衡，测 g_+- 与 g_++。

势：V(r) = q_i q_j * exp(-r/λ)/r，λ 大（长程屏蔽）。
"""

import numpy as np
from collections import defaultdict
from scipy.spatial import cKDTree

N = 4000
RHO = 0.15
LAM = 8.0
BETA = 1.0          # 1/kT
DT = 0.01
RCUT = 20.0


def force(pos, q, L):
    tree = cKDTree(pos, boxsize=L)
    pr = tree.query_pairs(RCUT, output_type="ndarray")
    f = np.zeros_like(pos)
    if len(pr) == 0:
        return f, 0.0
    i, j = pr[:, 0], pr[:, 1]
    d = pos[i] - pos[j]
    d -= L * np.round(d / L)
    r = np.hypot(d[:, 0], d[:, 1])
    r = np.maximum(r, 1e-9)
    qi_qj = q[i] * q[j]
    # dV/dr = -q_i q_j e^{-r/λ} (1/r² + 1/(λ r))
    dV = -qi_qj * np.exp(-r / LAM) * (1.0 / r ** 2 + 1.0 / (LAM * r))
    fz = -(dV / r)[:, None] * d      # F on i = -dV/dr * r̂
    np.add.at(f, i, fz)
    np.add.at(f, j, -fz)
    pe = float(np.sum(qi_qj * np.exp(-r / LAM) / r))
    return f, pe


def g_r(pos, q, L, nbins=40, rmax=12.0):
    tree = cKDTree(pos, boxsize=L)
    pr = tree.query_pairs(rmax, output_type="ndarray")
    d = pos[pr[:, 0]] - pos[pr[:, 1]]
    d -= L * np.round(d / L)
    r = np.hypot(d[:, 0], d[:, 1])
    qq = q[pr[:, 0]] * q[pr[:, 1]]
    hist = np.zeros((nbins, 2))      # [0]=异号, [1]=同号
    edges = np.linspace(0, rmax, nbins + 1)
    for k in range(nbins):
        m = (r >= edges[k]) & (r < edges[k + 1])
        hist[k, 0] = (m & (qq < 0)).sum()
        hist[k, 1] = (m & (qq > 0)).sum()
    rcent = 0.5 * (edges[1:] + edges[:-1])
    area = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    # 期望对数（无关联均匀分布）：(N/2)² × (环面积 / L²)
    expect = (N / 2) ** 2 * area / L ** 2
    g_pm = hist[:, 0] / np.maximum(expect, 1e-9)
    g_pp = hist[:, 1] / np.maximum(expect, 1e-9)
    return rcent, g_pm, g_pp


def main():
    L = float(np.sqrt(N / RHO))
    rng = np.random.default_rng(7)
    # 排斥初始（避免重叠）
    nc = 10 * N
    cand = rng.random((nc, 2)) * L
    adj = defaultdict(list)
    for a, b in cKDTree(cand, boxsize=L).query_pairs(0.8, output_type="ndarray"):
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
    q = np.ones(N)
    q[N // 2:] = -1.0
    vel = rng.normal(scale=0.7, size=(N, 2))
    vel -= vel.mean(0)

    print(f"2D 对称电解液：N={N}, ρ={RHO}, 屏蔽长 λ={LAM}")
    print(f"平均场预言：g(r)=1（电荷中性 ⇒ 无平均场）\n")

    # MD 平衡 + 恒温
    f, pe = force(pos, q, L)
    for s in range(4000):
        vel += 0.5 * DT * f
        pos = (pos + DT * vel) % L
        f, pe = force(pos, q, L)
        vel += 0.5 * DT * f
        if s % 20 == 0:
            T = (vel ** 2).mean() / 2
            vel *= np.sqrt(1 + 0.05 * (0.5 / max(T, 1e-9) - 1))
            vel -= vel.mean(0)

    r, g_pm, g_pp = g_r(pos, q, L)
    print(f"{'r':>5} {'g_+- (异号)':>12} {'g_++ (同号)':>12}")
    print("-" * 34)
    for k in range(0, 16):
        print(f"{r[k]:>5.2f} {g_pm[k]:>12.4f} {g_pp[k]:>12.4f}")
    print("\n判据：g_+- > 1（短程离子配对）且 g_++ < 1（同号排斥）⇒ 关联（超越平均场）非平凡")


if __name__ == "__main__":
    main()
