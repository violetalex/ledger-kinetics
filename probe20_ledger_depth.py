#!/usr/bin/env python3
"""
probe20_ledger_depth.py —— 新范式本体：深度 0 vs 深度 1 的关联账本

深度 0（分子混沌）：碰撞率 = 理论 Boltzmann 率  rho * 2*rc * <|g|>
深度 1（携带对关联）：碰撞率 = 理论率 × g(r_c)    —— g(r_c) 从平衡结构**实测**（物理输入，非拟合）

★ 关键诚实约束：**不做任何自由校准**。之前 probe13/15 按 MD 实测率校准，
等于把 g(r_c) 偷偷吸收掉了。这里深度 1 必须**预言** MD 的率，而不是拟合它。

判据：
  1. 率：深度 0 低报，深度 1 ×g(r_c) 应**预言** MD 实测率（无自由参数）。
  2. 弛豫：双流各向异性 A(t)，深度 1 应比深度 0 更接近 MD。
"""

import numpy as np
from collections import defaultdict
from scipy.spatial import cKDTree

from probe01_generation_excess import RC, wca_force
import probe12_dsmc as D

DT = 0.002
DMIN = 1.2


def equilibrate(rho, N=1200, seed=0, T0=1.0):
    L = float(np.sqrt(N / rho))
    rng = np.random.default_rng(seed)
    nc = 8 * N
    cand = rng.random((nc, 2)) * L
    adj = defaultdict(list)
    for a, b in cKDTree(cand, boxsize=L).query_pairs(DMIN, output_type="ndarray"):
        adj[a].append(b)
        adj[b].append(a)
    ban = np.zeros(nc, bool)
    acc = []
    for i in range(nc):
        if ban[i]:
            continue
        acc.append(i)
        for nb in adj[i]:
            ban[nb] = True
        if len(acc) == N:
            break
    pos = cand[acc].copy()
    N = len(pos)
    vel = rng.normal(size=(N, 2))
    vel -= vel.mean(0)
    vel *= np.sqrt(2 * T0 / (vel ** 2).mean())
    f, _ = wca_force(pos, L)
    for s in range(1500):
        vel += 0.5 * DT * f
        pos = (pos + DT * vel) % L
        f, _ = wca_force(pos, L)
        vel += 0.5 * DT * f
    return pos, vel, L


def measure_g_rc(pos, L, rc=RC):
    """平衡态的接触对关联 g(r_c)：r∈[rc, rc+dr) 的径向分布函数。"""
    N = len(pos)
    pr = cKDTree(pos, boxsize=L).query_pairs(rc * 1.35, output_type="ndarray")
    d = pos[pr[:, 0]] - pos[pr[:, 1]]
    d -= L * np.round(d / L)
    r = np.hypot(d[:, 0], d[:, 1])
    ring = r[(r >= rc) & (r < rc * 1.15)]
    rho = N / L ** 2
    area = np.pi * ((rc * 1.15) ** 2 - rc ** 2)
    expected = 0.5 * N * rho * area
    return float(len(ring) / max(expected, 1e-9))


def md_rate(pos, vel, L, nsteps=600):
    """平衡态 MD 实际碰撞率（进入 rc 的新对数）。"""
    N = len(vel)
    f, _ = wca_force(pos, L)
    prev = set(map(tuple, np.sort(cKDTree(pos, boxsize=L).query_pairs(RC, output_type="ndarray"), axis=1)))
    n = 0
    for s in range(nsteps):
        vel += 0.5 * DT * f
        pos = (pos + DT * vel) % L
        f, _ = wca_force(pos, L)
        vel += 0.5 * DT * f
        if s % 5 == 0:
            pr = cKDTree(pos, boxsize=L).query_pairs(RC, output_type="ndarray")
            cur = set(map(tuple, np.sort(pr, axis=1))) if len(pr) else set()
            n += len(cur - prev)
            prev = cur
    return 2.0 * n / N / (nsteps * DT)


def two_stream(pos, vel):
    rng = np.random.default_rng(5)
    sgn = np.where(rng.random(len(vel)) < 0.5, -1.0, 1.0)
    v = vel.copy()
    v[:, 0] += sgn * 1.2
    return v


def run_dsmc(v0, rho, rate_target, T=4.0, seed=0, Nds=6000):
    """DSMC，按 rate_target 设定尝试数（率 = 尝试×接受 → 精确到目标率）。"""
    d = np.load("runs/chi_table.npz")
    bs, gs, tab = d["bs"], d["gs"], d["tab"]
    rng = np.random.default_rng(seed)
    vd = np.tile(v0, (Nds // len(v0) + 1, 1))[:Nds]
    gmax = gs[-1]
    gbar = float(np.mean(np.linalg.norm(vd[rng.integers(0, Nds, 20000)] - vd[rng.integers(0, Nds, 20000)], axis=1)))
    # n_try 使 实际率 = rate_target：率 = 2*n_acc/N/dt, n_acc ≈ n_try*0.5*(gbar/gmax)
    n_try = int(rate_target * Nds * DT / (2 * (gbar / gmax))) + 1
    As = []
    nblk = int(T / (250 * DT))
    for blk in range(nblk):
        for _ in range(250):
            D.dsmc_step(vd, DT, rho, rng, bs, gs, tab, n_try=n_try)
        As.append(float(np.mean(vd[:, 0] ** 2) - np.mean(vd[:, 1] ** 2)))
    return np.array(As)


def run_md(pos, vel, L, T=4.0):
    f, _ = wca_force(pos, L)
    As = []
    nblk = int(T / (250 * DT))
    for blk in range(nblk):
        for _ in range(250):
            vel += 0.5 * DT * f
            pos = (pos + DT * vel) % L
            f, _ = wca_force(pos, L)
            vel += 0.5 * DT * f
        As.append(float(np.mean(vel[:, 0] ** 2) - np.mean(vel[:, 1] ** 2)))
    return np.array(As)


def main():
    for rho in (0.30, 0.50):
        pos, vel, L = equilibrate(rho)
        g_rc = measure_g_rc(pos, L)
        r_md = md_rate(pos, vel, L)
        # 理论率
        N = len(vel)
        rng = np.random.default_rng(0)
        gbar = float(np.mean(np.linalg.norm(vel[rng.integers(0, N, 20000)] - vel[rng.integers(0, N, 20000)], axis=1)))
        r_theo = rho * 2 * RC * gbar
        r_d1 = r_theo * g_rc
        print(f"\nrho={rho}: g(r_c)={g_rc:.3f}")
        print(f"  率: 理论(深度0)={r_theo:.3f}   理论×g(r_c)(深度1)={r_d1:.3f}   MD实测={r_md:.3f}")
        print(f"      深度0 偏差 {(r_md-r_theo)/r_md*100:+.1f}%   深度1 偏差 {(r_md-r_d1)/r_md*100:+.1f}%")

        # 双流弛豫
        v2 = two_stream(pos, vel)
        A_md = run_md(pos.copy(), v2.copy(), L)
        A_d0 = run_dsmc(v2, rho, r_theo, seed=1)
        A_d1 = run_dsmc(v2, rho, r_d1, seed=1)
        for k in (1, 4, 7):
            print(f"  t={(k+1)*0.5:.1f}: A_MD={A_md[k]:>7.4f}  A_d0={A_d0[k]:>7.4f}  A_d1={A_d1[k]:>7.4f}  "
                  f"(d0差{A_d0[k]-A_md[k]:+.3f} / d1差{A_d1[k]-A_md[k]:+.3f})")


if __name__ == "__main__":
    main()
