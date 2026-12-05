#!/usr/bin/env python3
"""
probe24_depth2_solver.py —— 深度 2 完成态：三元修正写进求解器

统一的短程高斯排斥 V(r)=4exp(-r²/0.6²)：
  MD 真值      = 全粒子力积分
  深度1        = 分量法：size2 二体 χ，size≥3 拆成两两二体
  深度2        = 分量法：size2 二体 χ，size3 精确三体积分，size≥4 拆二体

分量按「遭遇图」（距离 < rc 且接近 d·Δv<0）求连通分量。

判据：双流弛豫 A(t)=<vx²>-<vy²>，深度2 是否比深度1 更接近 MD。
"""

import numpy as np
from collections import defaultdict
from scipy.spatial import cKDTree
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

A, S = 4.0, 0.6
RC = 0.9          # 遭遇判据距离
DT = 0.005


def f_gauss(d):
    r = np.hypot(*d)
    if r < 1e-12:
        return np.zeros(2)
    dV = -2 * A * r / S ** 2 * np.exp(-(r / S) ** 2)
    return -(dV / r) * d


def components(pos, vel, L):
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
    gv = v[i] - v[j]
    g = np.linalg.norm(gv)
    if g < 1e-9:
        return
    b = 1.0 * rng.random()
    bi = np.clip(int(b / 2.0 * (len(bs) - 1)), 0, len(bs) - 1)
    gi = np.clip(int((g - gs[0]) / (gs[-1] - gs[0]) * (len(gs) - 1)), 0, len(gs) - 1)
    chi = tab[bi, gi]
    sign = rng.choice([-1.0, 1.0])
    ang = sign * chi
    ca, sa = np.cos(ang), np.sin(ang)
    gn = np.array([gv[0] * ca - gv[1] * sa, gv[0] * sa + gv[1] * ca])
    dv = 0.5 * (gn - gv)
    v[i] += dv
    v[j] -= dv


def three_body(v, pos, sub):
    """精确三体：子集 sub 用高斯力积分到分离。"""
    x = pos[sub].copy() - pos[sub[0]]
    vv = v[sub].copy()
    m = len(x)
    def F(xs):
        f = np.zeros((m, 2))
        for a in range(m):
            for b in range(a + 1, m):
                d = xs[a] - xs[b]
                fz = f_gauss(d)
                f[a] += fz
                f[b] -= fz
        return f
    f = F(x)
    dt = 0.001
    for _ in range(800):
        vv += 0.5 * dt * f
        x += dt * vv
        f = F(x)
        vv += 0.5 * dt * f
        if all(np.hypot(*(x[a] - x[b])) > RC for a in range(m) for b in range(a + 1, m)):
            break
    v[sub] = vv


def run(pos, vel, L, depth, T=5.0, seed=0):
    d = np.load("runs/chi_gauss.npz")
    bs, gs, tab = d["bs"], d["gs"], d["tab"]
    rng = np.random.default_rng(seed)
    nsteps = int(T / DT)
    A_ = []
    for s in range(nsteps):
        comps = components(pos, vel, L)
        for comp in comps:
            k = len(comp)
            if k == 1:
                continue
            elif k == 2:
                binary_scatter(vel, comp[0], comp[1], bs, gs, tab, rng)
            elif k == 3 and depth >= 2:
                three_body(vel, pos, comp)
            else:
                for a in range(k):
                    for b in range(a + 1, k):
                        binary_scatter(vel, comp[a], comp[b], bs, gs, tab, rng)
        pos = (pos + DT * vel) % L
        if (s + 1) % (nsteps // 5) == 0:
            A_.append(float(np.mean(vel[:, 0] ** 2) - np.mean(vel[:, 1] ** 2)))
    return np.array(A_)


def run_md(pos, vel, L, T=5.0):
    nsteps = int(T / DT)
    A_ = []
    def F(pos):
        N = len(pos)
        f = np.zeros((N, 2))
        pr = cKDTree(pos, boxsize=L).query_pairs(RC, output_type="ndarray")
        if len(pr):
            for i, j in pr:
                dd = pos[i] - pos[j]
                dd -= L * np.round(dd / L)
                fz = f_gauss(dd)
                f[i] += fz
                f[j] -= fz
        return f
    f = F(pos)
    for s in range(nsteps):
        vel += 0.5 * DT * f
        pos = (pos + DT * vel) % L
        f = F(pos)
        vel += 0.5 * DT * f
        if (s + 1) % (nsteps // 5) == 0:
            A_.append(float(np.mean(vel[:, 0] ** 2) - np.mean(vel[:, 1] ** 2)))
    return np.array(A_)


def init(N, rho, seed=0):
    L = float(np.sqrt(N / rho))
    rng = np.random.default_rng(seed)
    pos = rng.random((N, 2)) * L
    vel = rng.normal(scale=0.8, size=(N, 2))
    vel -= vel.mean(0)
    return pos, vel, L


def main():
    rho = 0.30
    N = 600
    for seed in (0, 1):
        pos, vel, L = init(N, rho, seed)
        sgn = np.random.default_rng(seed + 99).choice([-1.0, 1.0], N)
        vel[:, 0] += sgn * 1.0
        A_md = run_md(pos.copy(), vel.copy(), L)
        A_d1 = run(pos.copy(), vel.copy(), L, depth=1, seed=seed)
        A_d2 = run(pos.copy(), vel.copy(), L, depth=2, seed=seed)
        print(f"seed={seed} (N={N}, rho={rho}):")
        for k in (0, 2, 4):
            print(f"  t={(k+1)*1.0:.1f}: A_MD={A_md[k]:>7.4f} A_d1={A_d1[k]:>7.4f} A_d2={A_d2[k]:>7.4f}  "
                  f"(d1差{A_d1[k]-A_md[k]:+.3f} / d2差{A_d2[k]-A_md[k]:+.3f})")


if __name__ == "__main__":
    main()
