#!/usr/bin/env python3
"""
probe33_macroion.py —— 方向②：带电胶体的 Debye 屏蔽（MC 平衡）

物理：固定胶体（电荷 Q=-8）在 2D 对称电解液中心，吸引反离子形成电双层。
  平均场（Debye-Hückel）：云按 exp(-r/λ_D) 屏蔽，λ_D = 1/sqrt(2π β n q²)。
  关联（超越平均场）：短程离子配对/分层。

测：累计电荷 Q(r) = QM + r 内电解质净电荷。完美屏蔽 ⇒ Q(r)→0 (r→∞)。

用 Metropolis MC（库仑气体标准平衡），小盒子使云被包含。
"""

import numpy as np
from collections import defaultdict
from scipy.spatial import cKDTree

N = 500
RHO = 1.0
LAM = 50.0          # 长屏蔽 ⇒ 近库仑
QM = -8.0
BETA = 1.0


def total_energy(pos, q, L):
    tree = cKDTree(pos, boxsize=L)
    pr = tree.query_pairs(30.0, output_type="ndarray")
    E = 0.0
    if len(pr):
        i, j = pr[:, 0], pr[:, 1]
        d = pos[i] - pos[j]
        d -= L * np.round(d / L)
        r = np.hypot(d[:, 0], d[:, 1])
        E = float(np.sum(q[i] * q[j] * np.exp(-r / LAM) / np.maximum(r, 1e-9)))
    # 胶体-电解质
    cx, cy = L / 2, L / 2
    d0 = pos - np.array([cx, cy])
    d0 -= L * np.round(d0 / L)
    r0 = np.hypot(d0[:, 0], d0[:, 1])
    E += float(np.sum(QM * q * np.exp(-r0 / LAM) / np.maximum(r0, 1e-9)))
    return E


def mc_step(pos, q, L, E, dx=0.1):
    i = np.random.randint(len(pos))
    old = pos[i].copy()
    pos[i] = (pos[i] + np.random.normal(scale=dx, size=2)) % L
    # 排斥胶体核心
    cx, cy = L / 2, L / 2
    d0 = pos[i] - np.array([cx, cy])
    d0 -= L * np.round(d0 / L)
    if np.hypot(*d0) < 0.5:
        pos[i] = old
        return E, False
    Enew = total_energy(pos, q, L)
    dE = np.clip(BETA * (Enew - E), -50, 50)
    if np.random.random() < np.exp(-dE):
        return Enew, True
    pos[i] = old
    return E, False


def main():
    L = float(np.sqrt(N / RHO))
    rng = np.random.default_rng(7)
    pos = rng.random((N, 2)) * L
    q = np.ones(N)
    q[N // 2:] = -1.0
    # 挪开胶体核心
    cx, cy = L / 2, L / 2
    for i in range(N):
        d = pos[i] - np.array([cx, cy])
        d -= L * np.round(d / L)
        while np.hypot(*d) < 0.6:
            pos[i] = rng.random(2) * L
            d = pos[i] - np.array([cx, cy])
            d -= L * np.round(d / L)

    n = N / L ** 2
    lam_D = 1.0 / np.sqrt(2 * np.pi * BETA * n)
    print(f"2D 带电胶体：Q={QM}, N={N}, ρ={n:.2f}, 理论 λ_D={lam_D:.2f}")

    E = total_energy(pos, q, L)
    acc = 0
    for s in range(30000):
        E, ok = mc_step(pos, q, L, E)
        acc += ok
        if (s + 1) % 10000 == 0:
            # 调步长使接受率 ~0.3-0.5（简单版：固定）
            pass
    print(f"MC 平衡完成，接受率 {acc/30000:.2f}")

    # 累计电荷
    r = np.hypot(pos[:, 0] - cx, pos[:, 1] - cy)
    edges = np.linspace(0.5, L / 2, 20)
    print(f"\n{'r':>5} {'Q(r)':>8} {'Q(r)/|QM|':>9}")
    for e in edges[::2]:
        m = r < e
        Qr = QM + q[m].sum()
        print(f"{e:>5.2f} {Qr:>8.2f} {Qr/abs(QM):>9.3f}")


if __name__ == "__main__":
    main()
