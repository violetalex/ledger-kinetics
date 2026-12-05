#!/usr/bin/env python3
"""
probe36_nucleation.py —— 方向⑤：长程吸引下的临界核（成核/稀有事件）

物理：软长程吸引势下，均匀态 + 高斯密度种子。
  种子低于临界尺寸 → 溶解（亚临界）；高于 → 生长（超临界，成核）。
  临界尺寸 = 临界核，由吸引强度 vs 热（速度弥散）竞争决定。

用 Vlasov 平均场（O(N)）直接测临界核：扫种子宽度/幅度，看生长还是溶解。

化学意义：长程吸引下相变的成核路径，MD 因稀有事件需要指数长时间，范式直接算。
"""

import numpy as np
from scipy.fft import fft2, ifft2, fftfreq

N = 30000
L = 100.0
M = 128
DT = 0.05
S = 4.0          # 吸引程长
EPS = 1.6        # 吸引强度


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
    Vg = (-EPS * np.exp(-(R / S) ** 2)) * (dx * dx)
    Vg[0, 0] = Vg[1, 0]
    Vk = fft2(Vg)
    kx = 2j * np.pi * fftfreq(M, dx)
    ky = 2j * np.pi * fftfreq(M, dx)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    nk = fft2(n)
    Fx = -np.real(ifft2(KX * Vk * nk))
    Fy = -np.real(ifft2(KY * Vk * nk))
    return np.stack([Fx[np.clip(gx, 0, M - 1), np.clip(gy, 0, M - 1)],
                     Fy[np.clip(gx, 0, M - 1), np.clip(gy, 0, M - 1)]], 1)


def run_seed(seed_amp, seed_sigma, T0=1.0, T=8.0):
    rng = np.random.default_rng(7)
    pos = rng.random((N, 2)) * L
    vel = rng.normal(scale=np.sqrt(T0), size=(N, 2))
    vel -= vel.mean(0)
    # 中心高斯种子：把一部分粒子堆到中心
    cx = cy = L / 2
    # 用排斥重采样制造种子
    w = 1.0 + seed_amp * np.exp(-((pos[:, 0] - cx) ** 2 + (pos[:, 1] - cy) ** 2) / (2 * seed_sigma ** 2))
    pos = pos[rng.choice(N, N, p=w / w.sum())]
    # 测种子峰密度
    nsteps = int(T / DT)
    peak0 = peak_density(pos)
    peaks = [peak0]
    for s in range(nsteps):
        F = mean_field(pos)
        vel += 0.5 * DT * F
        pos = (pos + DT * vel) % L
        F = mean_field(pos)
        vel += 0.5 * DT * F
        if (s + 1) % (nsteps // 4) == 0:
            peaks.append(peak_density(pos))
    return np.array(peaks)


def peak_density(pos):
    dx = L / M
    gx = (pos[:, 0] / dx).astype(int) % M
    gy = (pos[:, 1] / dx).astype(int) % M
    n = np.zeros((M, M))
    np.add.at(n, (gx, gy), 1.0)
    return float(n.max())


def main():
    print(f"长程吸引（S={S}, eps={EPS}）临界核：种子命运 vs 尺寸")
    print(f"{'种子宽度σ':>9} {'种子幅度A':>9} {'初始峰':>8} {'末态峰':>8} {'命运':>6}")
    print("-" * 52)
    for sig in (3.0, 5.0, 8.0, 12.0):
        for amp in (0.5, 1.5):
            peaks = run_seed(amp, sig)
            grow = peaks[-1] / peaks[0] - 1
            fate = "生长" if grow > 0.05 else ("溶解" if grow < -0.05 else "临界")
            print(f"{sig:>9.1f} {amp:>9.1f} {peaks[0]:>8.1f} {peaks[-1]:>8.1f} {fate:>6}")


if __name__ == "__main__":
    main()
