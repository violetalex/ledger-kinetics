#!/usr/bin/env python3
"""
probe17_vlasov_clean.py —— 干净的平均场（深度 1）演示：纯吸引软势的坍缩

范式阶梯（软长程势）：
  d=0 = 自由流（无集体力）—— 无坍缩
  d=1 = 自由流 + 平均场（Vlasov）—— 坍缩
  真值 = N 体软势 —— 坍缩（d=1 应接近它）

为什么这个测试无歧义：
  纯吸引软势（Yukawa，无排斥核）下，密度隆起**必然坍缩**（中心密度升）。
  自由流不会坍缩。平均场（Vlasov）应逼近 N 体真值。
  这是「平均场 = 自由流缺的深度 1」的规范演示。

势：V(r) = -eps * exp(-r/lambda) / (r + r0)   （Yukawa，软核 r0 去奇点）
平均场：F^mf = -∫∇V(|x-y|) n(y) dy，FFT 谱法
真值：直接两两求和（N 小，可负担）
"""

import numpy as np
from scipy.fft import fft2, ifft2, fftfreq
from scipy.spatial import cKDTree

DT = 0.01
N = 2000
L = 40.0
EPS = 1.0
LAM = 6.0
R0 = 1.0
M = 64


def Vsoft(r):
    return -EPS * np.exp(-r / LAM) / (r + R0)


def fsoft(d, r2):
    """两体软力。d = pos_i - pos_j（从 j 指向 i）。
    F on i = -∇V = -(dV/dr)(d/r)，即**从 i 指向 j**（吸引）。
    dV/dr = eps e^{-r/lam}(1/(r+r0)^2 + 1/(lam(r+r0))) > 0。
    """
    r = np.sqrt(np.maximum(r2, 1e-12))
    dV = EPS * np.exp(-r / LAM) * (1.0 / (r + R0) ** 2 + 1.0 / (LAM * (r + R0)))
    return -(dV / np.maximum(r, 1e-12))[:, None] * d


def mean_field(pos):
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
    Vg = Vsoft(R) * (dx * dx)
    Vg[0, 0] = Vg[1, 0]
    Vk = fft2(Vg)
    nk = fft2(n)
    kx = 2j * np.pi * fftfreq(M, dx)
    ky = 2j * np.pi * fftfreq(M, dx)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    Fx = np.real(ifft2(KX * Vk * nk))
    Fy = np.real(ifft2(KY * Vk * nk))
    return np.stack([Fx[np.clip(gx, 0, M - 1), np.clip(gy, 0, M - 1)],
                     Fy[np.clip(gx, 0, M - 1), np.clip(gy, 0, M - 1)]], 1)


def density_bump(seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.random((N, 2)) * L
    cx = cy = L / 2
    w = 1.0 + 2.0 * np.exp(-((pos[:, 0] - cx) ** 2 + (pos[:, 1] - cy) ** 2) / (2 * 6.0 ** 2))
    pos = pos[rng.choice(N, N, p=w / w.sum())]
    vel = rng.normal(scale=0.3, size=(N, 2))
    vel -= vel.mean(0)
    return pos, vel


def center_mass(pos):
    cx = cy = L / 2
    return float(np.sum(np.hypot(pos[:, 0] - cx, pos[:, 1] - cy) < L / 4))


def nbody_force(pos):
    tree = cKDTree(pos, boxsize=L)
    pr = tree.query_pairs(8.0, output_type="ndarray")
    f = np.zeros_like(pos)
    if len(pr):
        i, j = pr[:, 0], pr[:, 1]
        d = pos[i] - pos[j]
        d -= L * np.round(d / L)
        r2 = (d * d).sum(1)
        fz = fsoft(d, r2)
        np.add.at(f, i, fz)
        np.add.at(f, j, -fz)
    return f


def run(mode, T=20.0, seed=0):
    """速度 Verlet：kick-drift-kick，能量守恒到 O(DT^2)。"""
    pos, vel = density_bump(seed)
    nsteps = int(T / DT)
    out = [center_mass(pos)]

    def force(pos):
        return nbody_force(pos) if mode == "nbody" else mean_field(pos)

    f = force(pos)
    for s in range(nsteps):
        if mode == "free":
            pos = (pos + DT * vel) % L
        else:
            vel = vel + 0.5 * DT * f
            pos = (pos + DT * vel) % L
            f = force(pos)
            vel = vel + 0.5 * DT * f
        if (s + 1) % (nsteps // 8) == 0:
            out.append(center_mass(pos))
    return np.array(out)


if __name__ == "__main__":
    print(f"纯吸引 Yukawa 软势坍缩测试：N={N}, eps={EPS}, lambda={LAM}")
    print("观测：中心半盒内粒子数（隆起坍缩 => 中心数升）\n")
    rows = {}
    for mode, tag in (("nbody", "N体真值"), ("free", "自由流(d=0)"), ("mf", "平均场(d=1)")):
        c = run(mode)
        rows[tag] = c
        print(f"  {tag:>12}: 中心粒子数 {c[0]:.0f} -> {c[-1]:.0f}   ({(c[-1]/c[0]-1)*100:+.1f}%)")
    # 判据：d=1 应比 d=0 更接近真值
    c_t = rows["N体真值"]; c_0 = rows["自由流(d=0)"]; c_1 = rows["平均场(d=1)"]
    err0 = np.abs(c_0[-1] - c_t[-1]); err1 = np.abs(c_1[-1] - c_t[-1])
    print(f"\n末态误差: d=0 差 {err0:.0f} 个粒子, d=1 差 {err1:.0f} 个粒子")
    print("  判词: " + ("PASS — 平均场补上了自由流缺的坍缩" if err1 < err0 else "FAIL — d=1 未逼近真值"))
