#!/usr/bin/env python3
"""
probe37_jax_vlasov.py —— JAX/GPU-ready 的 Vlasov 平均场（PIC）

部件（全部 GPU 友好）：
  1. 粒子沉积（scatter-add / bincount）
  2. FFT（jnp.fft，GPU 上走 cuFFT）
  3. 乘势的 Fourier 变换
  4. IFFT 得力场
  5. 力插值回粒子（gather）

本机只有 CPU，测 JAX/jit 的 XLA 加速；有 GPU 时 JAX 自动调度。
"""

import time
import numpy as np
import jax
import jax.numpy as jnp


def make_vlasov(L, M, S_rep=12.0, S_att=4.0, eps_rep=1.0, eps_att=2.0):
    """预计算势的 Fourier 变换，返回 jitted 一步函数。"""
    dx = L / M
    xs = (jnp.arange(M) - M // 2) * dx
    X, Y = jnp.meshgrid(xs, xs, indexing="ij")
    R = jnp.sqrt(X ** 2 + Y ** 2)
    Vg = (eps_rep * jnp.exp(-(R / S_rep) ** 2) - eps_att * jnp.exp(-(R / S_att) ** 2)) * (dx * dx)
    Vg = Vg.at[0, 0].set(Vg[1, 0])
    Vk = jnp.fft.fft2(Vg)

    kx = 2j * jnp.pi * jnp.fft.fftfreq(M, dx)
    ky = 2j * jnp.pi * jnp.fft.fftfreq(M, dx)
    KX, KY = jnp.meshgrid(kx, ky, indexing="ij")

    @jax.jit
    def step(pos, vel, DT):
        gx = (pos[:, 0] / dx).astype(jnp.int32) % M
        gy = (pos[:, 1] / dx).astype(jnp.int32) % M
        flat = gx * M + gy
        # 沉积：计数每格粒子数（NGP）
        n_flat = jnp.bincount(flat, length=M * M)
        n = (n_flat.reshape(M, M) / (dx * dx))
        n = n - n.mean()
        nk = jnp.fft.fft2(n)
        Fx = -jnp.fft.ifft2(KX * Vk * nk).real
        Fy = -jnp.fft.ifft2(KY * Vk * nk).real
        F = jnp.stack([Fx[gx, gy], Fy[gx, gy]], axis=1)
        vel = vel + DT * F
        pos = (pos + DT * vel) % L
        return pos, vel

    return step


def numpy_version(pos, vel, L, M, S_rep=12.0, S_att=4.0, eps_rep=1.0, eps_att=2.0, DT=0.05):
    """对照：numpy 版（probe29 的 mean_field + 平流）。"""
    from scipy.fft import fft2, ifft2, fftfreq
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
    Vg = (eps_rep * np.exp(-(R / S_rep) ** 2) - eps_att * np.exp(-(R / S_att) ** 2)) * (dx * dx)
    Vg[0, 0] = Vg[1, 0]
    Vk = fft2(Vg)
    nk = fft2(n)
    kx = 2j * np.pi * fftfreq(M, dx)
    ky = 2j * np.pi * fftfreq(M, dx)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    Fx = -np.real(ifft2(KX * Vk * nk))
    Fy = -np.real(ifft2(KY * Vk * nk))
    F = np.stack([Fx[gx, gy], Fy[gx, gy]], 1)
    vel = vel + DT * F
    pos = (pos + DT * vel) % L
    return pos, vel


def main():
    L, M = 200.0, 128
    DT = 0.05
    print("JAX/jit Vlasov 平均场吞吐（本机 CPU）\n")

    for N in (10 ** 5, 10 ** 6):
        rng = np.random.default_rng(7)
        pos = rng.random((N, 2)) * L
        vel = rng.normal(scale=0.5, size=(N, 2))

        step = make_vlasov(L, M)
        # 编译 + 预热
        pos_j = jnp.array(pos)
        vel_j = jnp.array(vel)
        _ = step(pos_j, vel_j, DT)
        _ = step(pos_j, vel_j, DT)
        pos_j, vel_j = _[0].block_until_ready(), _[1].block_until_ready()

        t0 = time.time()
        for _ in range(5):
            pos_j, vel_j = step(pos_j, vel_j, DT)
        pos_j.block_until_ready()
        t_jax = (time.time() - t0) / 5

        # numpy 对照
        pos_n, vel_n = pos.copy(), vel.copy()
        t0 = time.time()
        for _ in range(5):
            pos_n, vel_n = numpy_version(pos_n, vel_n, L, M)
        t_np = (time.time() - t0) / 5

        print(f"N={N}: JAX/jit {t_jax*1000:>8.2f} ms/步 | numpy {t_np*1000:>8.2f} ms/步 | 加速 {t_np/t_jax:>5.1f}x")

    print("\n注：本机无 GPU；有 GPU 时 JAX 自动走 cuFFT/GPU 沉积，加速比会远大于此。")


if __name__ == "__main__":
    main()
