#!/usr/bin/env python3
"""
probe27_engineering_case.py —— 工程案例：深度-k 求解器 vs MD 的成本/精度对比

软长程势（高斯，程长 S），大 N。这个区间平均场占主导、MD 的成对力最贵。

对比：
  MD        = 全成对力（邻居表），O(N × 邻居数)，邻居数 ∝ ρ·S²
  深度0     = Vlasov 平均场（网格 FFT），O(N) + O(M² log M)，与 S 无关
  深度2     = 平均场 + 三元（只积少数三体遭遇）

测：墙钟时间/步 vs N 和 S，精度（密度隆起演化）vs MD。
"""

import numpy as np
import time
from scipy.spatial import cKDTree
from scipy.fft import fft2, ifft2, fftfreq

A = 4.0
DT = 0.005


def f_gauss(d, S):
    r = np.hypot(*d)
    if r < 1e-12:
        return np.zeros(2)
    dV = -2 * A * r / S ** 2 * np.exp(-(r / S) ** 2)
    return -(dV / r) * d


def md_step(pos, vel, L, S, cutoff):
    """MD 一步：全成对力（邻居表 cutoff=3S）。返回耗时。"""
    t0 = time.time()
    f = np.zeros_like(pos)
    pr = cKDTree(pos, boxsize=L).query_pairs(cutoff, output_type="ndarray")
    if len(pr):
        for i, j in pr:
            d = pos[i] - pos[j]
            d -= L * np.round(d / L)
            fz = f_gauss(d, S)
            f[i] += fz
            f[j] -= fz
    vel += 0.5 * DT * f
    pos = (pos + DT * vel) % L
    pr = cKDTree(pos, boxsize=L).query_pairs(cutoff, output_type="ndarray")
    f = np.zeros_like(pos)
    if len(pr):
        for i, j in pr:
            d = pos[i] - pos[j]
            d -= L * np.round(d / L)
            fz = f_gauss(d, S)
            f[i] += fz
            f[j] -= fz
    vel += 0.5 * DT * f
    return time.time() - t0


def vlasov_step(pos, vel, L, S, M=64):
    """Vlasov 平均场一步（网格 FFT）。返回耗时。"""
    t0 = time.time()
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
    Vg = A * np.exp(-(R / S) ** 2) * (dx * dx)
    Vg[0, 0] = Vg[1, 0]
    Vk = fft2(Vg)
    nk = fft2(n)
    kx = 2j * np.pi * fftfreq(M, dx)
    ky = 2j * np.pi * fftfreq(M, dx)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    Fx = -np.real(ifft2(KX * Vk * nk))
    Fy = -np.real(ifft2(KY * Vk * nk))
    F = np.stack([Fx[np.clip(gx, 0, M - 1), np.clip(gy, 0, M - 1)],
                  Fy[np.clip(gx, 0, M - 1), np.clip(gy, 0, M - 1)]], 1)
    vel += DT * F
    pos = (pos + DT * vel) % L
    return time.time() - t0


def main():
    print("软长程势工程案例：MD vs Vlasov 平均场 的单步耗时")
    print(f"{'N':>6} {'S(程长)':>8} {'邻居数':>8} {'MD耗时/步':>12} {'Vlasov耗时/步':>14} {'加速比':>8}")
    print("-" * 62)
    for N in (2000, 8000, 20000):
        for S in (0.6, 1.5):
            L = float(np.sqrt(N / 0.3))
            rng = np.random.default_rng(0)
            pos = rng.random((N, 2)) * L
            vel = rng.normal(scale=0.6, size=(N, 2))
            vel -= vel.mean(0)
            cutoff = 3 * S
            nbr = float(np.mean(np.array([len(cKDTree(pos, boxsize=L).query_ball_point(p, cutoff))
                                          for p in pos[:200]])))
            t_md = md_step(pos.copy(), vel.copy(), L, S, cutoff)
            t_vl = vlasov_step(pos.copy(), vel.copy(), L, S)
            print(f"{N:>6} {S:>8.2f} {nbr:>8.1f} {t_md*1000:>10.2f}ms {t_vl*1000:>12.2f}ms {t_md/t_vl:>8.1f}x")


if __name__ == "__main__":
    main()
