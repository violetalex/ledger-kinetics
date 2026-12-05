#!/usr/bin/env python3
"""
probe25_pathB.py —— 路 B：软势的正确深度阶梯

高斯排斥 V(r)=4exp(-r²/0.6²)，密度隆起（非均匀，平均场非平凡）。

深度阶梯（软势正确顺序）：
  depth0 = Vlasov 平均场
  depth1 = Vlasov + 二体散射（离散涨落）
  depth2 = Vlasov + 二体 + 三元（三体精确）
  真值   = MD

判据：密度隆起演化（中心密度变化），逐层是否逼近 MD。
"""

import numpy as np
from collections import defaultdict
from scipy.spatial import cKDTree
from scipy.fft import fft2, ifft2, fftfreq
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

A, S = 4.0, 0.6
RC = 0.9
DT = 0.005
N = 2000
RHO0 = 0.30
M = 64


def V(r):
    return A * np.exp(-(r / S) ** 2)


def f_gauss(d):
    r = np.hypot(*d)
    if r < 1e-12:
        return np.zeros(2)
    dV = -2 * A * r / S ** 2 * np.exp(-(r / S) ** 2)
    return -(dV / r) * d


# ---- 保正势劈分：V = V_short(碰撞/三元) + V_long(平均场) ----
RC_SPLIT = 0.8
S_SHORT = 1.0 / np.sqrt(1.0 / S ** 2 + 1.0 / RC_SPLIT ** 2)


def V_short(r):
    return 4.0 * np.exp(-(r / S_SHORT) ** 2)


def V_long(r):
    return 4.0 * np.exp(-(r / S) ** 2) - V_short(r)     # >=0 保正


def f_short(d):
    r = np.hypot(*d)
    if r < 1e-12:
        return np.zeros(2)
    return (8.0 / S_SHORT ** 2) * np.exp(-(r / S_SHORT) ** 2) * d


def mean_field(pos, L):
    dx = L / M
    gx = (pos[:, 0] / dx).astype(int) % M
    gy = (pos[:, 1] / dx).astype(int) % M
    n = np.zeros((M, M))
    np.add.at(n, (gx, gy), 1.0)
    n /= (dx * dx)
    n -= n.mean()
    xs = (np.arange(M) - M // 2) * dx
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    R = np.sqrt(X * X + Y * Y)
    Vg = V_long(R) * (dx * dx)
    Vg[0, 0] = Vg[1, 0]
    Vk = fft2(Vg)
    nk = fft2(n)
    kx = 2j * np.pi * fftfreq(M, dx)
    ky = 2j * np.pi * fftfreq(M, dx)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    Fx = -np.real(ifft2(KX * Vk * nk))   # F = -∇(V*n)，排斥
    Fy = -np.real(ifft2(KY * Vk * nk))
    return np.stack([Fx[np.clip(gx, 0, M - 1), np.clip(gy, 0, M - 1)],
                     Fy[np.clip(gx, 0, M - 1), np.clip(gy, 0, M - 1)]], 1)


def components(pos, vel, L):
    pr = cKDTree(pos, boxsize=L).query_pairs(RC, output_type="ndarray")
    if len(pr) == 0:
        return [np.array([i]) for i in range(len(pos))]
    i, j = pr[:, 0], pr[:, 1]
    d = pos[i] - pos[j]
    d -= L * np.round(d / L)
    dv = vel[i] - vel[j]
    app = (d * dv).sum(1) < 0
    i, j = i[app], j[app]
    if len(i) == 0:
        return [np.array([k]) for k in range(len(pos))]
    r = np.concatenate([i, j])
    c = np.concatenate([j, i])
    g = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(pos), len(pos)))
    _, lab = connected_components(g, directed=False)
    comps = defaultdict(list)
    for k in range(len(pos)):
        comps[lab[k]].append(k)
    return [np.array(v) for v in comps.values()]


def binary_scatter(v, i, j, bs, gs, tab, rng):
    gv = v[i] - v[j]
    g = np.linalg.norm(gv)
    if g < 1e-9:
        return
    b = 0.9 * rng.random()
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


def three_body(v, pos, sub, fmf_sub=None):
    """精确三体：子集 sub 用完整高斯力积分到分离。"""
    x = pos[sub].copy() - pos[sub[0]]
    vv = v[sub].copy()
    m = len(x)
    def F(xs):
        f = np.zeros((m, 2))
        for a in range(m):
            for b in range(a + 1, m):
                d = xs[a] - xs[b]
                fz = f_short(d)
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


def run(pos, vel, L, depth, T=6.0, seed=0):
    d = np.load("runs/chi_gauss.npz")
    bs, gs, tab = d["bs"], d["gs"], d["tab"]
    rng = np.random.default_rng(seed)
    nsteps = int(T / DT)
    cent = []
    fmf = mean_field(pos, L) if depth >= 0 else np.zeros_like(pos)
    for s in range(nsteps):
        vel = vel + 0.5 * DT * fmf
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
        fmf = mean_field(pos, L)
        vel = vel + 0.5 * DT * fmf
        if (s + 1) % (nsteps // 5) == 0:
            cx = cy = L / 2
            cent.append(float(np.sum(np.hypot(pos[:, 0] - cx, pos[:, 1] - cy) < L / 4)))
    return np.array(cent)


def run_md(pos, vel, L, T=6.0):
    nsteps = int(T / DT)
    cent = []
    def F(pos):
        f = np.zeros_like(pos)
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
            cx = cy = L / 2
            cent.append(float(np.sum(np.hypot(pos[:, 0] - cx, pos[:, 1] - cy) < L / 4)))
    return np.array(cent)


def init_bump(seed=0):
    L = float(np.sqrt(N / RHO0))
    rng = np.random.default_rng(seed)
    pos = rng.random((N, 2)) * L
    cx = cy = L / 2
    w = 1.0 + 2.0 * np.exp(-((pos[:, 0] - cx) ** 2 + (pos[:, 1] - cy) ** 2) / (2 * (0.1 * L) ** 2))
    pos = pos[rng.choice(N, N, p=w / w.sum())]
    vel = rng.normal(scale=0.6, size=(N, 2))
    vel -= vel.mean(0)
    return pos, vel, L


def main():
    pos, vel, L = init_bump(0)
    print(f"高斯排斥密度隆起 (N={N}, rho0={RHO0}, 排斥=>隆起膨胀)")
    print("中心半盒粒子数随时间\n")
    for depth, tag in ((0, "Vlasov(深度0)"), (1, "Vlasov+二体(深度1)"),
                       (2, "Vlasov+二体+三元(深度2)")):
        c = run(pos.copy(), vel.copy(), L, depth)
        print(f"  {tag:>22}: {c[0]:.0f} -> {c[-1]:.0f}  ({(c[-1]/c[0]-1)*100:+.1f}%)")
    cm = run_md(pos.copy(), vel.copy(), L)
    print(f"  {'MD(真值)':>22}: {cm[0]:.0f} -> {cm[-1]:.0f}  ({(cm[-1]/cm[0]-1)*100:+.1f}%)")


if __name__ == "__main__":
    main()
