#!/usr/bin/env python3
"""
probe23_ternary_scattering_map.py —— 深度 2：单一三元遭遇的散射映射（非退化）

避开对称三重碰撞奇点，用非退化三元（三粒子不共点）。
比较同一构型两种出射：
  精确三体：F_i = Σ_j F_ij（全两体力）
  二体近似：F_i = F_{i,最近邻}（每粒子只与最近邻作用，忽略第三个）

★ 能量守恒检查确保精确积分稳定。
  差别 = 三元修正的量级。
"""

import numpy as np

from probe01_generation_excess import RC, RC2

DT = 0.0002


def wca_pair_force(d):
    r2 = float(d @ d)
    if r2 >= RC2 or r2 < 1e-16:
        return np.zeros(2)
    coeff = 48.0 * r2 ** -7 - 24.0 * r2 ** -4
    return -coeff * d


def wca_pot(d):
    r2 = float(d @ d)
    if r2 >= RC2 or r2 < 1e-16:
        return 0.0
    return 4.0 * (r2 ** -6 - r2 ** -3) + 1.0


def energy(x, v):
    ke = 0.5 * (v ** 2).sum()
    pe = sum(wca_pot(x[i] - x[j]) for i, j in ((0, 1), (0, 2), (1, 2)))
    return ke + pe


def integrate(x, v, mode, dt=DT, tmax=8.0):
    x = x.copy().astype(float)
    v = v.copy().astype(float)

    def force(x):
        f = np.zeros((3, 2))
        for i, j in ((0, 1), (0, 2), (1, 2)):
            dij = x[i] - x[j]
            fij = wca_pair_force(dij)
            if mode == "exact" or (mode == "binary" and _is_nearest(x, i, j)):
                f[i] += fij
                f[j] -= fij
        return f

    E0 = energy(x, v)
    f = force(x)
    n = int(tmax / dt)
    for _ in range(n):
        v += 0.5 * dt * f
        x += dt * v
        f = force(x)
        v += 0.5 * dt * f
        if all(np.hypot(*(x[i] - x[j])) > RC for i, j in ((0, 1), (0, 2), (1, 2))):
            break
    return x, v, energy(x, v) - E0


def _is_nearest(x, i, j):
    """粒子 i 的最近邻是不是 j。"""
    k = ({0, 1, 2} - {i, j}).pop()
    dij = np.hypot(*(x[i] - x[j]))
    dik = np.hypot(*(x[i] - x[k]))
    return dij <= dik


def main():
    print("非退化三元遭遇（1↔2 对撞 + 3 斜插）")
    print("精确三体 vs 二体近似（每粒子只与最近邻作用）\n")
    cases = [
        ("三体真实相遇", np.array([[0.0, 0.0], [0.0, 1.0], [0.7, 0.5]]),
         np.array([[0.0, 0.6], [0.0, -0.6], [-0.6, 0.0]])),
        ("3 离得远(对照)", np.array([[0.0, 0.0], [0.0, 1.5], [1.5, 0.75]]),
         np.array([[0.0, 0.6], [0.0, -0.6], [-0.6, 0.0]])),
    ]
    for name, x0, v0 in cases:
        xe, ve, dEe = integrate(x0, v0, "exact")
        xb, vb, dEb = integrate(x0, v0, "binary")
        # 出射速度之差（每粒子平均）
        dv = np.mean(np.linalg.norm(ve - vb, axis=1))
        print(f"{name}:")
        print(f"  能量漂移: 精确={dEe:+.2e}  二体={dEb:+.2e}")
        print(f"  出射速度差 |v_exact - v_binary| 平均 = {dv:.4f}")
        print()


if __name__ == "__main__":
    main()
