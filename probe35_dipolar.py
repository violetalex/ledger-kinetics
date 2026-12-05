#!/usr/bin/env python3
"""
probe35_dipolar.py —— 方向④：2D 偶极流体的长程各向异性对齐

2D 偶极作用 V = (μ_i·μ_j)/r² - 2(μ_i·r̂)(μ_j·r̂)/r²，各向异性长程。
平均场（FFT）：B(k) = 2π k̂(k̂·m(k))，m 为磁化矢量场。
偶极子弛豫：μ_i 转向局部场 B(r_i)，测磁化序参量 M=|<μ>|。

化学意义：铁磁流体/偶极胶体的自组装（链形成、对齐），MD 偶极 Ewald 昂贵，
范式 O(N) FFT 直接算。
"""

import numpy as np
from scipy.fft import fft2, ifft2, fftfreq

N = 20000
L = 100.0
M = 128


def mean_field(pos, mu):
    """磁化矢量场 → 偶极平均场 B。返回 B at 每个偶极子位置。"""
    dx = L / M
    gx = (pos[:, 0] / dx).astype(int) % M
    gy = (pos[:, 1] / dx).astype(int) % M
    mx = np.zeros((M, M))
    my = np.zeros((M, M))
    np.add.at(mx, (gx, gy), mu[:, 0])
    np.add.at(my, (gx, gy), mu[:, 1])
    mx /= (dx * dx)
    my /= (dx * dx)

    kx = 2 * np.pi * fftfreq(M, dx)
    ky = 2 * np.pi * fftfreq(M, dx)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    K2 = KX ** 2 + KY ** 2
    K2[0, 0] = 1.0          # 去 k=0 奇点

    mxk = fft2(mx)
    myk = fft2(my)
    # B(k) = 2π k̂(k̂·m(k))
    kdotm = (KX * mxk + KY * myk) / K2
    Bx = ifft2(KX * kdotm) * 2 * np.pi
    By = ifft2(KY * kdotm) * 2 * np.pi
    return np.stack([Bx.real[np.clip(gx, 0, M - 1), np.clip(gy, 0, M - 1)],
                     By.real[np.clip(gx, 0, M - 1), np.clip(gy, 0, M - 1)]], 1)


def main():
    rng = np.random.default_rng(7)
    pos = rng.random((N, 2)) * L
    th = rng.random(N) * 2 * np.pi
    mu = np.stack([np.cos(th), np.sin(th)], 1)

    print(f"2D 偶极流体：N={N}, 随机取向初态")
    M0 = np.linalg.norm(mu.mean(0))
    print(f"  初态磁化 M = {M0:.4f} (随机≈0)\n")

    # 弛豫：偶极子转向局部场（简单过阻尼）
    print(f"{'t':>5} {'磁化 M':>9} {'最近邻对齐':>9}")
    for t in range(1, 21):
        B = mean_field(pos, mu)
        # μ_i 转向 B（投影 + 小幅旋转）
        Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
        mu = mu + 0.3 * (Bn - mu)
        mu /= (np.linalg.norm(mu, axis=1, keepdims=True) + 1e-9)
        if t % 4 == 0:
            M = np.linalg.norm(mu.mean(0))
            print(f"{t:>5} {M:>9.4f} {_nn_align(pos, mu):>9.4f}")


def _nn_align(pos, mu):
    """最近邻偶极子对齐度（<μ_i·μ_j> 近邻平均）。"""
    from scipy.spatial import cKDTree
    tree = cKDTree(pos, boxsize=L)
    pr = tree.query_pairs(2.0, output_type="ndarray")
    if len(pr) == 0:
        return 0.0
    i, j = pr[:, 0], pr[:, 1]
    return float((mu[i] * mu[j]).sum(1).mean())


if __name__ == "__main__":
    main()
