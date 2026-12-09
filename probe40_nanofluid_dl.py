#!/usr/bin/env python3
"""
probe40_nanofluid_dl.py —— 纳米流体 EOR：带电纳米颗粒周围的离子配对（depth-1）

ledger-kinetics 方法：
  depth 0 = PB 平均场 = 光滑 Debye 云（无接触峰，g(r)=Boltzmann 因子）
  depth 1 = 离子配对 = 反离子在纳米颗粒表面的**接触富集**（g(r) 接触峰 > 1）

测：纳米颗粒-反离子径向分布 g_-(r)（反离子为正，纳米颗粒为负），
  对照 PB 平均场预言（光滑无峰）。接触峰 = depth-1 关联修正。

关键：小电荷 Q=-2（避免强凝聚）、中程 Yukawa（λ=5）、MC 退火平衡。
"""

import numpy as np
from collections import defaultdict
from scipy.spatial import cKDTree

N = 400
RHO = 1.0
LAM = 5.0
QM = -2.0
BETA = 1.0


def one_E(i, pos, q, L):
    xi = pos[i]
    d = pos - xi
    d -= L * np.round(d / L)
    r = np.hypot(d[:, 0], d[:, 1])
    r[i] = 1e9
    E = float(np.sum(q * q[i] * np.exp(-r / LAM) / np.maximum(r, 1e-9)))
    d0 = xi - np.array([L/2, L/2])
    d0 -= L * np.round(d0 / L)
    r0 = np.hypot(*d0)
    if r0 > 0.5:
        E += QM * q[i] * np.exp(-r0 / LAM) / max(r0, 1e-9)
    return E


def main():
    L = float(np.sqrt(N / RHO))
    rng = np.random.default_rng(7)
    pos = rng.random((N, 2)) * L
    q = np.ones(N)
    q[201:] = -1.0          # 净 +2 平衡 Q=-2
    cx = cy = L / 2
    for i in range(N):
        d = pos[i] - np.array([cx, cy])
        d -= L * np.round(d / L)
        while np.hypot(*d) < 0.6:
            pos[i] = rng.random(2) * L
            d = pos[i] - np.array([cx, cy])
            d -= L * np.round(d / L)

    n = N / L ** 2
    lam_D = 1.0 / np.sqrt(2 * np.pi * BETA * n)
    print(f"纳米颗粒 Q={QM}，电解液 N={N}，ρ={n:.2f}，λ_D={lam_D:.2f}")
    print(f"depth-0（PB）预言：光滑 Debye 云，无接触峰\n")

    # MC 退火平衡
    acc = 0
    for s in range(100000):
        beta = 1.0 / (4.0 - 3.0 * s / 100000)
        i = np.random.randint(N)
        old = pos[i].copy()
        Ei = one_E(i, pos, q, L)
        pos[i] = (pos[i] + np.random.normal(scale=0.2, size=2)) % L
        d0 = pos[i] - np.array([cx, cy])
        d0 -= L * np.round(d0 / L)
        if np.hypot(*d0) < 0.5:
            pos[i] = old
            continue
        Ef = one_E(i, pos, q, L)
        dE = np.clip(beta * (Ef - Ei), -50, 50)
        if np.random.random() < np.exp(-dE):
            acc += 1
        else:
            pos[i] = old
    print(f"MC 完成，接受率 {acc/100000:.2f}\n")

    # 纳米颗粒-离子径向分布 g(r)（反离子=正，共离子=负）
    r = np.hypot(pos[:, 0] - cx, pos[:, 1] - cy)
    nbins = 20
    edges = np.linspace(0.5, 6.0, nbins + 1)
    rcent = 0.5 * (edges[1:] + edges[:-1])
    ring_area = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    # 期望：均匀分布下每个环内的离子数 = N/2（每类）* 环面积/总面积
    expect_per_type = (N / 2) * ring_area / L ** 2

    print(f"{'r':>6} {'g_-反离子(正)':>14} {'g_+共离子(负)':>14}")
    print("-" * 40)
    for k in range(0, nbins, 2):
        m = (r >= edges[k]) & (r < edges[k + 1])
        g_counter = (m & (q > 0)).sum() / max(expect_per_type[k], 1e-9)
        g_co = (m & (q < 0)).sum() / max(expect_per_type[k], 1e-9)
        print(f"{rcent[k]:>6.2f} {g_counter:>14.4f} {g_co:>14.4f}")

    # 接触离子配对
    m_contact = (r >= 0.5) & (r < 1.0)
    g_contact = (m_contact & (q > 0)).sum() / max(expect_per_type[0], 1e-9)
    print(f"\n接触处反离子富集 g_- = {g_contact:.3f}（PB 平均场无此接触峰）")
    print(f"⇒ depth-1 离子配对修正 = {g_contact - 1.0:+.3f}")


if __name__ == "__main__":
    main()
