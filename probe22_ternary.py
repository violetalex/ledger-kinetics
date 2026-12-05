#!/usr/bin/env python3
"""
probe22_ternary.py —— 深度 2：三元（三体）修正本体

分量精确积分（论文 whole-component 的操作化）：
  每步按「遭遇图」（接触 + 接近 d·Δv<0）求连通分量：
    size 2  → 二体散射（χ 表）
    size 3  → **三体力精确积分**（不拆二体）    ← 深度 2 与深度 1 的唯一差别
    size≥4  → 拆成两两二体

对比：
  深度1 = size≥3 也拆二体
  深度2 = size 3 精确三体积分
  真值 = MD

判据：深度 2 是否比深度 1 更接近 MD（率的修正、或双流弛豫 A(t)）。
"""

import numpy as np
from collections import defaultdict
from scipy.spatial import cKDTree
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from probe01_generation_excess import RC, RC2, wca_force
import probe20_ledger_depth as P20

DT = 0.002


def wca_force_local(x):
    """无周期边界的小簇 WCA 力（size≤4）。"""
    m = len(x)
    if m < 2:
        return np.zeros_like(x), 0.0
    d = x[:, None, :] - x[None, :, :]
    r2 = (d * d).sum(-1)
    np.fill_diagonal(r2, np.inf)
    r2c = np.maximum(r2, 1e-12)
    coeff = 48.0 * r2c ** -7 - 24.0 * r2c ** -4
    coeff = np.where(r2 < RC2, coeff, 0.0)
    f = (coeff[:, :, None] * d).sum(1)
    pe = float(np.sum(np.where(r2 < RC2, 4.0 * (r2c ** -6 - r2c ** -3) + 1.0, 0.0)) / 2.0)
    return f, pe


def encounter_components(pos, vel, L):
    N = len(pos)
    pr = cKDTree(pos, boxsize=L).query_pairs(RC, output_type="ndarray")
    if len(pr) == 0:
        return [np.array([i]) for i in range(N)]
    i, j = pr[:, 0], pr[:, 1]
    d = pos[i] - pos[j]
    d -= L * np.round(d / L)
    dv = vel[i] - vel[j]
    app = (d * dv).sum(1) < 0
    i, j = i[app], j[app]
    if len(i) == 0:
        return [np.array([k]) for k in range(N)]
    r = np.concatenate([i, j])
    c = np.concatenate([j, i])
    g = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(N, N))
    _, lab = connected_components(g, directed=False)
    comps = defaultdict(list)
    for k in range(N):
        comps[lab[k]].append(k)
    return [np.array(v) for v in comps.values()]


def binary_scatter(v, i, j, bs, gs, tab, rng):
    """一对粒子的二体散射（χ 表）。"""
    gv = v[i] - v[j]
    g = np.linalg.norm(gv)
    if g < 1e-9:
        return
    b = RC * rng.random()
    bi = np.clip(int(b / RC * (len(bs) - 1) / 0.999), 0, len(bs) - 1)
    gi = np.clip(int((g - gs[0]) / (gs[-1] - gs[0]) * (len(gs) - 1)), 0, len(gs) - 1)
    chi = tab[bi, gi]
    sign = rng.choice([-1.0, 1.0])
    ang = sign * chi
    ca, sa = np.cos(ang), np.sin(ang)
    gn = np.array([gv[0] * ca - gv[1] * sa, gv[0] * sa + gv[1] * ca])
    dv = 0.5 * (gn - gv)
    v[i] += dv
    v[j] -= dv


def three_body(v, x, sub, L, nsteps=10, dt=0.002):
    """三体精确积分：子集 sub 用无周期 WCA 力积分 nsteps 小步。"""
    xs = x[sub].copy()
    vs = v[sub].copy()
    # 搬进局部框，避免跨周期
    xs -= xs[0]
    f, _ = wca_force_local(xs)
    for _ in range(nsteps):
        vs += 0.5 * dt * f
        xs += dt * vs
        f, _ = wca_force_local(xs)
        vs += 0.5 * dt * f
    v[sub] = vs


def run_component(pos, vel, L, rho, depth, T=3.0, seed=0):
    d = np.load("runs/chi_table.npz")
    bs, gs, tab = d["bs"], d["gs"], d["tab"]
    rng = np.random.default_rng(seed)
    nsteps = int(T / DT)
    A = []
    for s in range(nsteps):
        comps = encounter_components(pos, vel, L)
        for comp in comps:
            k = len(comp)
            if k == 1:
                continue
            elif k == 2:
                binary_scatter(vel, comp[0], comp[1], bs, gs, tab, rng)
            elif k == 3 and depth >= 2:
                three_body(vel, pos, comp, L)
            else:
                # 拆成两两二体
                for a in range(k):
                    for b in range(a + 1, k):
                        binary_scatter(vel, comp[a], comp[b], bs, gs, tab, rng)
        # ★ 自由流（不再加 MD 力，避免双重计数）
        pos = (pos + DT * vel) % L
        if (s + 1) % (nsteps // 6) == 0:
            A.append(float(np.mean(vel[:, 0] ** 2) - np.mean(vel[:, 1] ** 2)))
    return np.array(A)


def main():
    for rho in (0.30, 0.50):
        pos, vel, L = P20.equilibrate(rho)
        v2 = P20.two_stream(pos, vel)
        A_md = P20.run_md(pos.copy(), v2.copy(), L, T=3.0)
        A_d1 = run_component(pos.copy(), v2.copy(), L, rho, depth=1)
        A_d2 = run_component(pos.copy(), v2.copy(), L, rho, depth=2)
        print(f"\nrho={rho}:")
        for k in (0, 3, 5):
            print(f"  t={(k+1)*0.5:.1f}: A_MD={A_md[k]:>7.4f}  A_d1={A_d1[k]:>7.4f}  A_d2={A_d2[k]:>7.4f}  "
                  f"(d1差{A_d1[k]-A_md[k]:+.3f} / d2差{A_d2[k]-A_md[k]:+.3f})")


if __name__ == "__main__":
    main()
