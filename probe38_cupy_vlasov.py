#!/usr/bin/env python3
"""
probe38_cupy_vlasov.py —— CuPy (GPU) 版 Vlasov 平均场，测 RTX 2060 吞吐

CuPy 是 numpy 的 GPU 替代：cp.bincount（沉积）、cp.fft（cuFFT）、gather（插值）。
对比 probe37 的 JAX/CPU 与 numpy/CPU 数字。
"""

import time
import numpy as np
import cupy as cp

cp.cuda.Device(0).use()


def make_step(L, M, S_rep=12.0, S_att=4.0, eps_rep=1.0, eps_att=2.0):
    dx = L / M
    xs = (cp.arange(M) - M // 2) * dx
    X, Y = cp.meshgrid(xs, xs, indexing="ij")
    R = cp.sqrt(X ** 2 + Y ** 2)
    Vg = (eps_rep * cp.exp(-(R / S_rep) ** 2) - eps_att * cp.exp(-(R / S_att) ** 2)) * (dx * dx)
    Vg[0, 0] = Vg[1, 0]
    Vk = cp.fft.fft2(Vg)
    kx = 2j * cp.pi * cp.fft.fftfreq(M, dx)
    ky = 2j * cp.pi * cp.fft.fftfreq(M, dx)
    KX, KY = cp.meshgrid(kx, ky, indexing="ij")

    def step(pos, vel, DT):
        gx = (pos[:, 0] / dx).astype(cp.int32) % M
        gy = (pos[:, 1] / dx).astype(cp.int32) % M
        flat = gx * M + gy
        n_flat = cp.bincount(flat, minlength=M * M)
        n = n_flat.reshape(M, M) / (dx * dx)
        n = n - n.mean()
        nk = cp.fft.fft2(n)
        Fx = -cp.fft.ifft2(KX * Vk * nk).real
        Fy = -cp.fft.ifft2(KY * Vk * nk).real
        F = cp.stack([Fx[gx, gy], Fy[gx, gy]], axis=1)
        vel = vel + DT * F
        pos = (pos + DT * vel) % L
        return pos, vel

    return step


def main():
    L, M, DT = 200.0, 128, 0.05
    print("CuPy (RTX 2060) Vlasov 平均场吞吐\n")

    step = make_step(L, M)
    for N in (10 ** 5, 10 ** 6, 10 ** 7):
        rng = np.random.default_rng(7)
        pos = cp.asarray(rng.random((N, 2)) * L)
        vel = cp.asarray(rng.normal(scale=0.5, size=(N, 2)))
        # 预热（编译 cuFFT plan）
        for _ in range(3):
            pos, vel = step(pos, vel, DT)
        cp.cuda.Stream.null.synchronize()
        t0 = time.time()
        for _ in range(10):
            pos, vel = step(pos, vel, DT)
        cp.cuda.Stream.null.synchronize()
        t = (time.time() - t0) / 10
        print(f"N={N:>8}: {t*1000:>8.2f} ms/步")

    print("\n对比（probe37，本机 CPU）：JAX N=1e5 0.76ms / N=1e6 14.3ms；numpy 83.6/113ms")


if __name__ == "__main__":
    main()
