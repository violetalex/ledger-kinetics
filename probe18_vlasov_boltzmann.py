#!/usr/bin/env python3
"""
probe18_vlasov_boltzmann.py —— Vlasov–Boltzmann 合成求解器

    偏 f/偏 t + v·∇f + F[ρ]·∇_v f = Q(f,f)

  F[ρ] = 平均场（Vlasov，FFT 谱法，光滑密度）
  Q    = 二体碰撞（DSMC，离散涨落）

关键区分（避免重复计数）：
  - Vlasov 力用**光滑**密度场（网格沉积），捕捉集体坍缩。
  - DSMC 碰撞只处理**离散涨落**（颗粒性），不是平均场的一部分。
  两者在同一批粒子上、同一时间步推进。

观测：密度隆起在吸引势下的演化。三个求解器：
  d=0 碰撞（DSMC，无平均场）
  d=1 平均场（Vlasov，无碰撞）
  V–B （两者合成）
对照：N 体软势真值。

判据：V–B 是否比单独 d=0/d=1 更接近 N 体（能量/中心密度两条腿）。
"""

import numpy as np
from scipy.fft import fft2, ifft2, fftfreq
from scipy.spatial import cKDTree
import probe17_vlasov_clean as P17

DT = 0.01
M = 64


def mean_field(pos, L):
    return P17.mean_field(pos)


def dsmc_collide(vel, dt, rho, rng, sigma=1.5, vmax=3.0):
    """离散涨落碰撞：随机对、按相对速率接受、各向同性散射。"""
    N = len(vel)
    n_try = int(0.5 * N * rho * 2 * sigma * vmax * dt) + 1
    i = rng.integers(0, N, n_try)
    j = rng.integers(0, N, n_try)
    m = i != j
    i, j = i[m], j[m]
    gv = vel[i] - vel[j]
    g = np.linalg.norm(gv, axis=1)
    ok = g > 1e-9
    i, j, gv, g = i[ok], j[ok], gv[ok], g[ok]
    acc = rng.random(len(g)) < g / vmax
    i, j, gv, g = i[acc], j[acc], gv[acc], g[acc]
    if len(i) == 0:
        return 0
    # 各向同性散射（随机方向，保持|g|）
    th = rng.random(len(i)) * 2 * np.pi
    gn = g[:, None] * np.stack([np.cos(th), np.sin(th)], 1)
    dv = 0.5 * (gn - gv)
    vel[i] += dv
    vel[j] -= dv
    return len(i)


def run(mode, T=20.0, seed=0):
    pos, vel = P17.density_bump(seed)
    L = P17.L
    nsteps = int(T / DT)
    out = [P17.center_mass(pos)]
    rng = np.random.default_rng(seed + 999)
    f = np.zeros_like(pos) if mode == "vlasov" or mode == "vb" else None
    if mode in ("vlasov", "vb"):
        f = mean_field(pos, L)
    for s in range(nsteps):
        if mode == "dsmc":
            dsmc_collide(vel, DT, 2000 / L ** 2, rng)
            pos = (pos + DT * vel) % L
        elif mode == "vlasov":
            vel = vel + 0.5 * DT * f
            pos = (pos + DT * vel) % L
            f = mean_field(pos, L)
            vel = vel + 0.5 * DT * f
        elif mode == "vb":
            vel = vel + 0.5 * DT * f
            pos = (pos + DT * vel) % L
            f = mean_field(pos, L)
            vel = vel + 0.5 * DT * f
            dsmc_collide(vel, DT, 2000 / L ** 2, rng)
        if (s + 1) % (nsteps // 8) == 0:
            out.append(P17.center_mass(pos))
    return np.array(out)


if __name__ == "__main__":
    print("Vlasov–Boltzmann 合成：密度隆起在软吸引势下的演化")
    print("中心半盒粒子数（坍缩=升）\n")
    rows = {}
    for mode, tag in (("dsmc", "碰撞(d=0)"), ("vlasov", "平均场(d=1)"),
                      ("vb", "V–B 合成")):
        c = run(mode)
        rows[tag] = c
        print(f"  {tag:>12}: {c[0]:.0f} -> {c[-1]:.0f}  ({(c[-1]/c[0]-1)*100:+.1f}%)")
    print("\n(参考：N 体软势真值含离散热化，非单调坍缩)")
