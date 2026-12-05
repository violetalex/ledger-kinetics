#!/usr/bin/env python3
"""
probe16_vlasov.py —— 深度 1 = DSMC + 平均场（Vlasov），非均匀测试

范式阶梯：
  d=0 = DSMC（二体散射，无集体力）—— probe12/14 已建
  d=1 = DSMC + 平均场力 F^mf = -∫∇V(|x-y|) n(y) dy —— 本脚本
  d=∞ = MD

为什么非均匀测试是必须的：
  平均场在**均匀**系统里为 0（这正是 probe15 在均匀双流里测不到大效应的原因）。
  非均匀（密度隆起）下平均场非平凡：吸引势会把隆起拉向坍缩，DSMC（无平均场）不会。

平均场的谱实现（软核势，Fourier 有限）：
  V_mf(r) = -4 / (r^6 + a^6)      匹配 LJ 尾 -4/r^6，r=0 处有限
  F^mf = -∇(V_mf * n)，卷积用 FFT；n 由粒子 CIC 沉积到网格

对照：同一初值下跑 MD（真值）、DSMC(d=0)、DSMC+MF(d=1)，
比较密度隆起的演化（是否坍缩）。
"""

import numpy as np
from scipy.fft import fft2, ifft2, fftfreq
from collections import defaultdict
from scipy.spatial import cKDTree
import probe14_lj as P

DT = 0.004
N = 4000
RHO0 = 0.05           # 平均密度（稀薄）
A_MF = 0.6            # 平均场软核半径
GAMMA = 1.0           # 平均场强度系数（可调）

# ---------------------------------------------------------------- 平均场
def mean_field(pos, L, M=64, a=A_MF, gamma=GAMMA):
    """F^mf_i = -gamma * ∇(V_mf * n)，FFT 网格法。返回 (N,2) 力。"""
    dx = L / M
    gx = (pos[:, 0] / dx).astype(int) % M
    gy = (pos[:, 1] / dx).astype(int) % M
    n = np.zeros((M, M))
    np.add.at(n, (gx, gy), 1.0)
    n /= (dx * dx)                     # 数密度
    nbar = n.mean()
    n -= nbar                           # 只取扰动（均匀部分力为零，去常数漂移）
    # V_mf 的 Fourier：径向对称，用实空间网格算再 FFT
    xs = np.arange(M) - M // 2
    X, Y = np.meshgrid(xs * dx, xs * dx, indexing="ij")
    R = np.sqrt(X * X + Y * Y)
    V = -4.0 / (R ** 6 + a ** 6) * (dx * dx)
    V[0, 0] = V[1, 0]                  # 去 r=0 奇点（软核，用邻值）
    Vk = fft2(V)
    nk = fft2(n)
    # F = -gamma ∇(V*n) => 谱空间 F_k = -gamma * i k (Vk * nk)
    kx = 2j * np.pi * fftfreq(M, dx)
    ky = 2j * np.pi * fftfreq(M, dx)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    Fx = -gamma * np.real(ifft2(KX * Vk * nk))
    Fy = -gamma * np.real(ifft2(KY * Vk * nk))
    # 插值回粒子（最近邻，M=64 下足够演示）
    fi = np.clip(gx, 0, M - 1)
    fj = np.clip(gy, 0, M - 1)
    return np.stack([Fx[fi, fj], Fy[fi, fj]], 1)


# ---------------------------------------------------------------- 初值
def density_bump(N, L, seed=0, amp=0.8, sigma=0.12):
    """均匀背景 + 中心高斯密度隆起。返回位置 + 速度。"""
    rng = np.random.default_rng(seed)
    pos = rng.random((N, 2)) * L
    # 用拒绝采样把中心密度抬高
    cx, cy = L / 2, L / 2
    w = 1.0 + amp * np.exp(-((pos[:, 0] - cx) ** 2 + (pos[:, 1] - cy) ** 2) / (2 * sigma * sigma * L * L))
    # 简单做法：直接按 w 重新采样位置（重要性重采样）
    probs = w / w.sum()
    idx = rng.choice(N, N, p=probs)
    pos = pos[idx]
    vel = rng.normal(scale=0.5, size=(N, 2))
    vel -= vel.mean(0)
    return pos, vel


def radial_profile(pos, L, nbins=24):
    cx, cy = L / 2, L / 2
    r = np.sqrt((pos[:, 0] - cx) ** 2 + (pos[:, 1] - cy) ** 2)
    return np.histogram(r, bins=nbins, range=(0, L / 2))[0].astype(float)


# ---------------------------------------------------------------- 主对照
def run_solvers(seed=0, T=8.0, mode="md"):
    L = float(np.sqrt(N / RHO0))
    pos, vel = density_bump(N, L, seed)
    bs, gs, tab = (np.load("runs/chi_lj.npz")["bs"], np.load("runs/chi_lj.npz")["gs"],
                   np.load("runs/chi_lj.npz")["tab"])
    rng = np.random.default_rng(seed + 100)
    nsteps = int(T / DT)
    profiles = [radial_profile(pos, L)]
    f, pe = P.lj_force(pos, L) if mode == "md" else (np.zeros_like(pos), 0.0)
    for s in range(nsteps):
        if mode == "md":
            vel += 0.5 * DT * f
            pos = (pos + DT * vel) % L
            f, pe = P.lj_force(pos, L)
            vel += 0.5 * DT * f
        elif mode == "dsmc":
            P.dsmc_step(vel, DT, RHO0, rng, bs, gs, tab,
                        n_try=int(0.5 * N * RHO0 * 2 * P.RCJJ * 2.2 * DT) + 1)
            pos = (pos + DT * vel) % L
        elif mode == "vlasov":
            fmf = mean_field(pos, L)
            vel += DT * fmf
            P.dsmc_step(vel, DT, RHO0, rng, bs, gs, tab,
                        n_try=int(0.5 * N * RHO0 * 2 * P.RCJJ * 2.2 * DT) + 1)
            pos = (pos + DT * vel) % L
        if (s + 1) % (nsteps // 6) == 0:
            profiles.append(radial_profile(pos, L))
    return np.array(profiles)


if __name__ == "__main__":
    import json
    print(f"密度隆起测试：N={N}, rho0={RHO0}, 平均场强度 gamma={GAMMA}")
    print("观测：中心密度（隆起处）随时间的演化 —— 吸引势下应坍缩（中心密度升）\n")
    for mode, tag in (("md", "MD(真值)"), ("dsmc", "DSMC(d=0)"), ("vlasov", "DSMC+MF(d=1)")):
        profs = run_solvers(mode=mode)
        # 中心 1/4 半径内的粒子数
        center = profs[:, :6].sum(1)
        print(f"  {tag:>12}: 中心密度 {center[0]:.1f} -> {center[-1]:.1f}   "
              f"({(center[-1]/center[0]-1)*100:+.1f}%)")
    json.dump({"done": True}, open("runs/probe16_done.json", "w"))
