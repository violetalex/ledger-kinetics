#!/usr/bin/env python3
"""
probe13_dsmc_scan.py —— 深度 0 (DSMC) vs 真值 (MD)，扫 BG 参数 g

修掉的错误：
  ★ 冲击参数分布。2D 的 dσ = db，故 b 在 [0, RC] 上**均匀**；
    旧代码用 b = RC*sqrt(u)（三维惯例），把散射偏向大 b（擦过）。

流程（每个密度）：
  1. 实测 MD 的碰撞率（穿越计数，含不应期），据此标定 DSMC 的尝试数
  2. 同初值下跑 MD 与 DSMC
  3. 比 A(t) = <vx^2> - <vy^2>，多样子给误差棒

A 的差就是"深度 >= 1 的账本"要修的东西。
"""

import json
import sys
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

import probe12_dsmc as D
from probe01_generation_excess import RC, wca_force

DT = 0.002
DMIN = 1.20
U0, TTH = 1.5, 0.3


def init_vel(N, seed):
    r = np.random.default_rng(seed)
    s = r.choice([-1.0, 1.0], N)
    v = np.empty((N, 2))
    v[:, 0] = s * U0
    v[:, 1] = 0.0
    return v + r.normal(scale=np.sqrt(TTH), size=(N, 2))


def place(N0, L, seed):
    rng = np.random.default_rng(seed)
    nc = 8 * N0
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
        if len(acc) == N0:
            break
    return cand[acc].copy()


def md_rate(pos, vel, L, nsteps=1200):
    """MD 碰撞率/粒子/时间：新进入 RC 的对数（含不应期，每 5 步取一次）。"""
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


def run_pair(rho, fac, T=4.0, seed=0, Nmd=1200, Nds=6000):
    L = float(np.sqrt(Nmd / rho))
    pos = place(Nmd, L, 100 + seed)
    N = len(pos)
    vel = init_vel(N, 1000 + seed)
    f, _ = wca_force(pos, L)
    e0 = 0.5 * (vel ** 2).sum() + _
    d = np.load("runs/chi_table.npz")
    bs, gs, tab = d["bs"], d["gs"], d["tab"]
    rng = np.random.default_rng(2000 + seed)
    vd = init_vel(Nds, 3000 + seed)
    nt = int(0.5 * Nds * rho * 2 * RC * fac * DT) + 1

    ts, As, Ad = [], [], []
    nblk = int(round(T / (250 * DT)))
    for blk in range(nblk):
        for _ in range(250):
            vel += 0.5 * DT * f
            pos = (pos + DT * vel) % L
            f, _ = wca_force(pos, L)
            vel += 0.5 * DT * f
            D.dsmc_step(vd, DT, rho, rng, bs, gs, tab, n_try=nt)
        ts.append((blk + 1) * 250 * DT)
        As.append(float(np.mean(vel[:, 0] ** 2) - np.mean(vel[:, 1] ** 2)))
        Ad.append(float(np.mean(vd[:, 0] ** 2) - np.mean(vd[:, 1] ** 2)))
    e1 = 0.5 * (vel ** 2).sum() + wca_force(pos, L)[1]
    return np.array(ts), np.array(As), np.array(Ad), abs(e1 - e0) / e0


def main():
    dens = [float(x) for x in sys.argv[1:]] or [0.15, 0.35, 0.55]
    NS = 3
    out = {}
    print(f"{'rho':>6} {'g=2pRC^2':>9} {'MD率':>7} {'fac':>6} {'dE':>9}  "
          f"{'t':>4} {'A_MD':>14} {'A_DSMC':>14} {'差':>9} {'sigma':>6}")
    print("-" * 100)
    for rho in dens:
        # 标定：先测 MD 率
        L = float(np.sqrt(1200 / rho))
        p0 = place(1200, L, 999)
        v0 = init_vel(len(p0), 999)
        rate = md_rate(p0, v0, L)
        # 用一次短跑定 fac：测得率 / (0.5*N*rho*2RC*DT 的基线)
        fac = 3.0 * rate / max(2 * rho * RC * 2.2, 1e-9)   # 初猜，随后按实测微调
        # 微调一次
        d = np.load("runs/chi_table.npz")
        rng = np.random.default_rng(5)
        vd = init_vel(6000, 5)
        test_fac = 3.0
        ncol = 0
        for _ in range(400):
            ncol += D.dsmc_step(vd, DT, rho, rng, d["bs"], d["gs"], d["tab"],
                                n_try=int(0.5 * 6000 * rho * 2 * RC * test_fac * DT) + 1)
        r_test = 2 * ncol / 6000 / (400 * DT)
        fac = test_fac * rate / max(r_test, 1e-9)

        Ts, AMs, ADs, dEs = [], [], [], []
        for s in range(NS):
            ts, Am, Ad, dE = run_pair(rho, fac, seed=s)
            Ts.append(ts); AMs.append(Am); ADs.append(Ad); dEs.append(dE)
        AM = np.mean(AMs, 0); AD = np.mean(ADs, 0)
        sAM = np.std(AMs, 0, ddof=1) / np.sqrt(NS)
        sAD = np.std(ADs, 0, ddof=1) / np.sqrt(NS)
        for k, t in enumerate(Ts[0]):
            if k % 4: continue
            dd = AD[k] - AM[k]
            sig = np.hypot(sAM[k], sAD[k])
            print(f"{rho:>6.2f} {2*rho*RC*RC:>9.3f} {rate:>7.3f} {fac:>6.2f} "
                  f"{max(dEs):>9.1e}  {t:>4.1f} {AM[k]:>7.4f}±{sAM[k]:<5.4f} "
                  f"{AD[k]:>7.4f}±{sAD[k]:<5.4f} {dd:>+9.4f} {abs(dd)/max(sig,1e-9):>6.1f}")
        out[str(rho)] = dict(g=2*rho*RC*RC, rate=rate, fac=fac, dE=max(dEs),
                             t=Ts[0].tolist(), A_MD=AM.tolist(), A_DSMC=AD.tolist(),
                             sA_MD=sAM.tolist(), sA_DSMC=sAD.tolist())
        print()
    json.dump(out, open("runs/probe13_scan.json", "w"), indent=2)
    print("-> runs/probe13_scan.json")


if __name__ == "__main__":
    main()
