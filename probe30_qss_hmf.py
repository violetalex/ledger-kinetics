#!/usr/bin/env python3
"""
probe30_qss_hmf.py —— 方向①：长程系统准稳态 QSS（Hamiltonian Mean Field 模型）

HMF：N 粒子在环上（角 θ，动量 p），长程平均场：
  H = Σ p²/2 + (1/2N) Σ[1-cos(θ_i-θ_j)]
  磁化 M = (1/N)(Σcosθ, Σsinθ)，力 F = -M_x sinθ + M_y cosθ

waterbag 初值：θ 均匀 [0,2π]，p 均匀 [-p_max, p_max]
  能量 U = p_max²/6 + 0.5，临界 U_c=0.75（U<U_c 不稳定→磁化 QSS）

Lynden-Bell 预测：QSS 相空间分布是 Fermi-Dirac（不是热平衡 Maxwell-Boltzmann）。
本脚本：跑 waterbag → 测 M(t) 是否稳定（QSS 形成）+ QSS 的速度分布。
"""

import numpy as np


def hmf_force(theta):
    Mx = np.mean(np.cos(theta))
    My = np.mean(np.sin(theta))
    return -Mx * np.sin(theta) + My * np.cos(theta), np.hypot(Mx, My)


def run(p_max, N=200000, T=60.0, dt=0.02):
    rng = np.random.default_rng(7)
    theta = rng.random(N) * 2 * np.pi
    p = rng.uniform(-p_max, p_max, N)
    F, M = hmf_force(theta)
    Mt = [M]
    for step in range(int(T / dt)):
        p += 0.5 * dt * F
        theta = (theta + dt * p) % (2 * np.pi)
        F, M = hmf_force(theta)
        p += 0.5 * dt * F
        if step % 50 == 0:
            Mt.append(M)
    return theta, p, np.array(Mt)


def main():
    print("HMF waterbag → QSS（Lynden-Bell 暴力弛豫）")
    print(f"{'p_max':>6} {'U':>6} {'M_QSS':>8} {'判':>6}")
    print("-" * 32)
    for p_max in (0.4, 0.6, 0.8, 1.0):
        U = p_max ** 2 / 6 + 0.5
        theta, p, Mt = run(p_max)
        M_qss = Mt[-100:].mean()
        # QSS 判据：末段磁化稳定（震荡小）且非零
        std = Mt[-100:].std()
        print(f"{p_max:>6.2f} {U:>6.3f} {M_qss:>8.4f} {'QSS' if M_qss>0.05 and std<0.01 else '热/无磁'}")


if __name__ == "__main__":
    main()
