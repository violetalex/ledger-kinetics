#!/usr/bin/env python3
"""
probe15_lj_map.py —— 深度 0 失效边界图（LJ 吸引势）

在 (rho, T) 网格上测：深度 0 (DSMC) 与真值 (MD) 的各向异性弛豫差。

每个态点：
  1. 恒温预平衡 -> 双流扰动 -> NVE
  2. 测 MD 在扰动后的碰撞率
  3. 用**分数次尝试**（累加器）把 DSMC 的碰撞率对齐到 MD
  4. 多种子平均，给 SEM

输出 Delta = A_DSMC - A_MD，在 t=0.5 与 t=1.0。Delta 越大 => 深度 0 越不够，账本越有东西可修。
"""

import json
import sys
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

import probe14_lj as P

DT = 0.002
N = 1400
NSEEDS = 6
T_PERT = 1.2


def place(rho, seed):
    L = float(np.sqrt(N / rho))
    rng = np.random.default_rng(seed)
    nc = 10 * N
    cand = rng.random((nc, 2)) * L
    adj = defaultdict(list)
    for a, b in cKDTree(cand, boxsize=L).query_pairs(P.DMIN, output_type="ndarray"):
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
    return cand[acc].copy(), L


def dsmc_frac(vel, dt, rho, rng, tab, n_float, acc_box):
    """分数次尝试：把小数部分攒起来。"""
    acc_box[0] += n_float
    k = int(acc_box[0])
    acc_box[0] -= k
    if k <= 0:
        return 0
    return P.dsmc_step(vel, dt, rho, rng, tab["bs"], tab["gs"], tab["tab"], n_try=k)


def one_point(rho, T, seed, tab):
    pos, L = place(rho, 1000 + seed)
    n = len(pos)
    rng = np.random.default_rng(2000 + seed)
    vel = rng.normal(scale=np.sqrt(T), size=(n, 2))
    vel -= vel.mean(0)
    f, pe = P.lj_force(pos, L)
    for s in range(1500):
        vel += 0.5 * DT * f
        pos = (pos + DT * vel) % L
        f, pe = P.lj_force(pos, L)
        vel += 0.5 * DT * f
        if s % 20 == 0:
            Tc = (vel ** 2).mean() / 2
            vel *= np.sqrt(1 + 0.05 * (T / max(Tc, 1e-9) - 1))
            vel -= vel.mean(0)
    # 双流扰动
    sgn = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    vel[:, 0] += sgn * T_PERT
    vel -= vel.mean(0)

    # --- MD 碰撞率（前 0.25 时间）---
    f, pe = P.lj_force(pos, L)
    prev = set(map(tuple, np.sort(cKDTree(pos, boxsize=L).query_pairs(P.RCJJ, output_type="ndarray"), axis=1)))
    ncol = 0
    ST = 125
    for s in range(ST):
        vel += 0.5 * DT * f
        pos = (pos + DT * vel) % L
        f, pe = P.lj_force(pos, L)
        vel += 0.5 * DT * f
        if s % 5 == 0:
            pr = cKDTree(pos, boxsize=L).query_pairs(P.RCJJ, output_type="ndarray")
            cur = set(map(tuple, np.sort(pr, axis=1))) if len(pr) else set()
            ncol += len(cur - prev)
            prev = cur
    rateMD = 2.0 * ncol / n / (ST * DT)

    # --- DSMC 参考率（用 n=4 试跑一小段，线性外推） ---
    vtmp = vel.copy()
    rngt = np.random.default_rng(9000 + seed)
    nct = 0
    accb = [0.0]
    for _ in range(125):
        nct += dsmc_frac(vtmp, DT, rho, rngt, tab, 4.0, accb)
    rate4 = 2.0 * nct / n / (125 * DT)
    n_float = 4.0 * rateMD / max(rate4, 1e-9)

    # --- 正式：MD 与 DSMC 同步跑 ---
    vd = vel.copy()
    rngd = np.random.default_rng(7000 + seed)
    accb = [0.0]
    As, Ad = [], []
    f, pe = P.lj_force(pos, L)
    for blk in range(4):
        for _ in range(125):
            vel += 0.5 * DT * f
            pos = (pos + DT * vel) % L
            f, pe = P.lj_force(pos, L)
            vel += 0.5 * DT * f
            dsmc_frac(vd, DT, rho, rngd, tab, n_float, accb)
        As.append(float(np.mean(vel[:, 0] ** 2) - np.mean(vel[:, 1] ** 2)))
        Ad.append(float(np.mean(vd[:, 0] ** 2) - np.mean(vd[:, 1] ** 2)))
    return np.array(As), np.array(Ad), rateMD


def main():
    tab = dict(np.load("runs/chi_lj.npz"))
    rhos = [0.30, 0.45, 0.60]
    Ts = [0.65, 0.90]
    res = {}
    print(f"{'rho':>5} {'T':>5} {'MD率':>7} | {'t':>4} {'A_MD':>15} {'A_DSMC':>15} {'Delta':>9}")
    print("-" * 78)
    for rho in rhos:
        for T in Ts:
            As, Ad, rates = [], [], []
            for sd in range(NSEEDS):
                a, d, r = one_point(rho, T, sd, tab)
                As.append(a); Ad.append(d); rates.append(r)
            AM = np.mean(As, 0); AD = np.mean(Ad, 0)
            sA = np.std(As, 0, ddof=1) / np.sqrt(NSEEDS)
            sD = np.std(Ad, 0, ddof=1) / np.sqrt(NSEEDS)
            key = f"{rho:.2f}_{T:.2f}"
            res[key] = dict(rho=rho, T=T, rate=float(np.mean(rates)),
                            A_MD=AM.tolist(), A_DSMC=AD.tolist(),
                            sA_MD=sA.tolist(), sA_DSMC=sD.tolist())
            for k, t in ((1, 0.5), (3, 1.0)):
                print(f"{rho:>5.2f} {T:>5.2f} {np.mean(rates):>7.3f} | {t:>4.1f} "
                      f"{AM[k]:>7.4f}±{sA[k]:<7.4f} {AD[k]:>7.4f}±{sD[k]:<7.4f} "
                      f"{AD[k]-AM[k]:>+9.4f}")
    json.dump(res, open("runs/probe15_map.json", "w"), indent=2)
    print("\n-> runs/probe15_map.json")


if __name__ == "__main__":
    main()
