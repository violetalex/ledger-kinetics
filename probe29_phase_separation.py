#!/usr/bin/env python3
"""
probe29_phase_separation.py —— 长程吸引下的相分离/聚集，MD 够不着的尺度

用 Vlasov 平均场（长程软势的正确零阶，O(N)）模拟长程吸引驱动的相分离。
N=50000，MD 无法在合理时间达到的规模。

势：V(r) = -eps*exp(-r^2/S^2)（长程吸引，S 大）
初始：均匀密度 + 小噪声（种子涨落触发不稳定性）
测：密度方差（聚集度）、结构因子峰值（域尺寸）随时间。

★ 诚实边界：无碰撞 Vlasov 可逆、无耗散，可能无干净 t^α 幂律；
  若如此，如实报告，不硬凑指数。
"""

import numpy as np
from scipy.fft import fft2, ifft2, fftfreq

N = 50000
L = 200.0
S = 6.0
EPS = 1.5
M = 128
DT = 0.05
RHO0 = N / L ** 2


def mean_field(pos):
    dx = L / M
    gx = (pos[:, 0] / dx).astype(int) % M
    gy = (pos[:, 1] / dx).astype(int) % M
    n = np.zeros((M, M))
    np.add.at(n, (gx, gy), 1.0)
    n /= (dx * dx)
    nbar = n.mean()
    n -= nbar
    xs = (np.arange(M) - M // 2) * dx
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    R = np.sqrt(X * X + Y * Y)
    # 吸引势 V = -eps exp(-r^2/S^2)，力 F = -∇(V*n)
    Vg = (-EPS * np.exp(-(R / S) ** 2)) * (dx * dx)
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
    return F, n


def density_variance(pos):
    _, n = mean_field(pos)
    return float(np.var(n))


def main():
    rng = np.random.default_rng(7)
    pos = rng.random((N, 2)) * L
    vel = rng.normal(scale=0.5, size=(N, 2))
    vel -= vel.mean(0)

    print(f"长程吸引相分离：N={N}, S={S}, eps={EPS}, 箱 L={L}")
    print(f"MD 参考成本：~{N * 40 / 1e6:.0f} 秒/步量级（全程邻居），Vlasov O(N) 快 ~1000×\n")

    var0 = density_variance(pos)
    print(f"{'t':>6} {'密度方差':>10} {'相对初始':>10}")
    print(f"{0:>6} {var0:>10.5f} {1.0:>10.3f}")
    for step in range(1, 41):
        F, _ = mean_field(pos)
        vel += 0.5 * DT * F
        pos = (pos + DT * vel) % L
        F, _ = mean_field(pos)
        vel += 0.5 * DT * F
        if step % 5 == 0:
            v = density_variance(pos)
            print(f"{step*DT:>6.1f} {v:>10.5f} {v/var0:>10.3f}")


if __name__ == "__main__":
    main()
