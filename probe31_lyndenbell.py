#!/usr/bin/env python3
"""
probe31_lyndenbell.py —— 解 Lynden-Bell 自洽方程，得 M_QSS(U)

Lynden-Bell QSS（Fermi-Dirac）：
  f(θ,p) = η/(1+exp(β(ε-μ))),  ε=p²/2+1-M cosθ,  η=1/(4π p_max)

三自洽条件：质量=1、磁化 M、能量 U。
做法：扫 β；对每个 β 二分 μ 使质量=1（内部迭代 M 到不动点）。
"""

import numpy as np

NTH = 200
NP = 400
PMAX_EXT = 8.0


def fermi(beta, eps, mu, eta):
    x = beta * (eps - mu)
    return eta / (1.0 + np.exp(np.clip(x, -60, 60)))


def solve(beta, mu, M, p_max, TH, P, dth, dp):
    eta = 1.0 / (4 * np.pi * p_max)
    # 迭代 M 到不动点
    for _ in range(300):
        eps = 0.5 * P ** 2 + 1.0 - M * np.cos(TH)
        f = fermi(beta, eps, mu, eta)
        Mnew = (f * np.cos(TH)).sum() * dth * dp
        if abs(Mnew - M) < 1e-6:
            break
        M = Mnew
    eps = 0.5 * P ** 2 + 1.0 - M * np.cos(TH)
    f = fermi(beta, eps, mu, eta)
    mass = f.sum() * dth * dp
    U = (f * eps).sum() * dth * dp
    return mass, M, U


def main():
    th = np.linspace(0, 2 * np.pi, NTH, endpoint=False)
    p = np.linspace(-PMAX_EXT, PMAX_EXT, NP)
    TH, P = np.meshgrid(th, p, indexing="ij")
    dth = 2 * np.pi / NTH
    dp = 2 * PMAX_EXT / (NP - 1)

    print(f"{'p_max':>6} {'U_LB':>7} {'M_LB':>7} {'β':>6} {'μ':>6}")
    print("-" * 38)
    for p_max in (0.4, 0.6, 0.8, 1.0, 1.15):
        rows = []
        for beta in np.linspace(0.3, 30.0, 40):
            # 二分 μ 使 mass=1
            lo, hi = -2.0, 2.0
            M = 0.3
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                mass, M, U = solve(beta, mid, M, p_max, TH, P, dth, dp)
                if mass > 1.0:
                    lo = mid
                else:
                    hi = mid
            mu = 0.5 * (lo + hi)
            mass, M, U = solve(beta, mu, M, p_max, TH, P, dth, dp)
            if abs(mass - 1) < 0.05:
                rows.append((U, M, beta, mu, mass))
        if rows:
            # 取 β 最大（最冷/最低能）的解，即低能磁化支
            U, M, beta, mu, mass = rows[0]
            print(f"{p_max:>6.2f} {U:>7.4f} {M:>7.4f} {beta:>6.1f} {mu:>6.3f}")


if __name__ == "__main__":
    main()
