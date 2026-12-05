#!/usr/bin/env python3
"""
probe34_salr_design.py —— 方向③：SALR 自组装设计规则（簇尺寸 vs 排斥程长）

SALR：短程吸引（聚簇）+ 长程排斥（限制簇并合）⇒ 有限簇（微相分离）。
平衡簇尺寸由两段势的竞争决定。

本脚本：扫长程排斥程长 S_rep，测平衡簇尺寸（结构因子峰值 2π/k_peak），
得「设计规则」：簇尺寸如何随 S_rep 增长。

化学意义：软物质自组装（胶体簇、蛋白聚集）里，如何调势得到想要的簇尺寸。
"""

import numpy as np
from scipy.fft import fft2, fftfreq

N = 50000
L = 200.0
M = 128
DT = 0.05
S_ATT = 4.0
EPS_ATT = 2.0
EPS_REP = 1.0


def mean_field(pos, S_rep):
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
    Vg = (EPS_REP * np.exp(-(R / S_rep) ** 2) - EPS_ATT * np.exp(-(R / S_ATT) ** 2)) * (dx * dx)
    Vg[0, 0] = Vg[1, 0]
    Vk = fft2(Vg)
    nk = fft2(n)
    kx = 2j * np.pi * fftfreq(M, dx)
    ky = 2j * np.pi * fftfreq(M, dx)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    Fx = -np.real(fft2.__self__.ifft2(KX * Vk * nk)) if False else None
    return None, n


def run_to_equil(S_rep, seed=7):
    """跑 SALR 到平衡，返回平衡簇尺寸（结构因子峰值）。"""
    import numpy as np
    from scipy.fft import ifft2
    rng = np.random.default_rng(seed)
    pos = rng.random((N, 2)) * L
    vel = rng.normal(scale=0.5, size=(N, 2))
    vel -= vel.mean(0)

    dx = L / M
    xs = (np.arange(M) - M // 2) * dx
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    R = np.sqrt(X * X + Y * Y)
    Vg = (EPS_REP * np.exp(-(R / S_rep) ** 2) - EPS_ATT * np.exp(-(R / S_ATT) ** 2)) * (dx * dx)
    Vg[0, 0] = Vg[1, 0]
    Vk = fft2(Vg)
    kx = 2j * np.pi * fftfreq(M, dx)
    ky = 2j * np.pi * fftfreq(M, dx)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")

    def force(p):
        gx = (p[:, 0] / dx).astype(int) % M
        gy = (p[:, 1] / dx).astype(int) % M
        n = np.zeros((M, M))
        np.add.at(n, (gx, gy), 1.0)
        n /= (dx * dx)
        n -= n.mean()
        nk = fft2(n)
        Fx = -np.real(ifft2(KX * Vk * nk))
        Fy = -np.real(ifft2(KY * Vk * nk))
        return np.stack([Fx[np.clip(gx, 0, M - 1), np.clip(gy, 0, M - 1)],
                         Fy[np.clip(gx, 0, M - 1), np.clip(gy, 0, M - 1)]], 1)

    for s in range(140):
        F = force(pos)
        vel += 0.5 * DT * F
        pos = (pos + DT * vel) % L
        F = force(pos)
        vel += 0.5 * DT * F

    # 结构因子峰值
    gx = (pos[:, 0] / dx).astype(int) % M
    gy = (pos[:, 1] / dx).astype(int) % M
    n = np.zeros((M, M))
    np.add.at(n, (gx, gy), 1.0)
    n /= (dx * dx)
    n -= n.mean()
    nk = fft2(n)
    S = np.abs(nk) ** 2
    kr = 2 * np.pi * fftfreq(M, dx)          # 实数 k（结构因子用）
    KXr, KYr = np.meshgrid(kr, kr, indexing="ij")
    K = np.sqrt(KXr ** 2 + KYr ** 2)
    kb = np.linspace(0.05, 3.0, 60)
    Sb = []
    for i in range(len(kb) - 1):
        m = (K >= kb[i]) & (K < kb[i + 1])
        Sb.append(S[m].mean() if m.sum() > 0 else 0)
    kpeak = kb[np.argmax(Sb)]
    return 2 * np.pi / kpeak


def main():
    print("SALR 自组装设计规则：簇尺寸 vs 长程排斥程长 S_rep")
    print(f"(短程吸引 S_att={S_ATT}, eps_att={EPS_ATT}, eps_rep={EPS_REP})")
    print(f"{'S_rep':>7} {'S_rep/S_att':>11} {'平衡簇尺寸':>11}")
    print("-" * 34)
    for S_rep in (6.0, 8.0, 10.0, 12.0, 15.0, 18.0):
        sz = run_to_equil(S_rep)
        print(f"{S_rep:>7.1f} {S_rep/S_ATT:>11.2f} {sz:>11.1f}")


if __name__ == "__main__":
    main()
