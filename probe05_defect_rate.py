#!/usr/bin/env python3
"""
probe05_defect_rate.py —— 测「缺陷率」，即 cent:cancellation 的 simple 性判据。

原文定义（03-centering.tex:490-499）：一个 singleton root 的显示族若
  (a) 全部结束在独立的 f(t_{j-1}) 上，且
  (b) 整层内避开其他所有族的每一条显示轨迹
则它与它的 tensor-subtraction 项**精确相消**。不满足 (b) 的族成为缺陷。

计算对应物：层 [t_j, t_j+b] 内，根粒子 i 是否与任何其他粒子逼近到 r_c 以内。
  - 否 -> clean -> 抵消，不进账本
  - 是 -> defective -> 进账本，携带小因子

BG 小参数（二维）：g = 2*rho*r_c   （单位面积内，碰撞截面长度 2r_c 扫过的比例）

预测：缺陷率 ~ 1 - exp(-nu*b)，nu = 2*rho*r_c*<|g|>  => 小 b 时线性于 b、线性于 g。

这一步测的是**物理部分**。算法部分（细网格增益 chi_eps）是设计量，不能从 MD 测，见 MESH_GAIN.md。
"""

import json
import sys
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from probe01_generation_excess import RC, wca_force

DT = 0.002
CHECK_EVERY = 5
DMIN = 1.0


def init_gas(N, L, T0=1.0, seed=0):
    rng = np.random.default_rng(seed)
    ncand = int(6 * N)
    cand = rng.random((ncand, 2)) * L
    adj = defaultdict(list)
    for a, b in cKDTree(cand, boxsize=L).query_pairs(DMIN, output_type="ndarray"):
        adj[a].append(b)
        adj[b].append(a)
    banned = np.zeros(ncand, dtype=bool)
    acc = []
    for i in range(ncand):
        if banned[i]:
            continue
        acc.append(i)
        for nb in adj[i]:
            banned[nb] = True
        if len(acc) == N:
            break
    pos = cand[acc].copy()
    vel = rng.normal(scale=np.sqrt(T0), size=(N, 2))
    vel -= vel.mean(0)
    vel *= np.sqrt(2.0 * T0 / (vel * vel).mean())
    return pos, vel


def run(rho, b_list, N=2000, n_steps=5000, seed=0, T0=1.0):
    L = float(np.sqrt(N / rho))
    pos, vel = init_gas(N, L, T0, seed)
    f, pe = wca_force(pos, L)
    e0 = 0.5 * np.sum(vel * vel) + pe

    nb = {b: int(round(b / (DT * CHECK_EVERY))) for b in b_list}
    touched = {b: np.zeros(N, dtype=bool) for b in b_list}
    cnt = {b: 0 for b in b_list}
    frac_sum = {b: 0.0 for b in b_list}
    ncell = {b: 0 for b in b_list}
    contact_count = {b: 0 for b in b_list}

    step = 0
    while step < n_steps:
        vel += 0.5 * DT * f
        pos = (pos + DT * vel) % L
        f, pe = wca_force(pos, L)
        vel += 0.5 * DT * f
        step += 1

        if step % CHECK_EVERY == 0:
            pr = cKDTree(pos, boxsize=L).query_pairs(RC, output_type="ndarray")
            if len(pr):
                touched_all = np.zeros(N, dtype=bool)
                touched_all[pr[:, 0]] = True
                touched_all[pr[:, 1]] = True
            else:
                touched_all = np.zeros(N, dtype=bool)

            for b in b_list:
                touched[b] |= touched_all
                contact_count[b] += len(pr)
                cnt[b] += 1
                if cnt[b] >= nb[b]:
                    frac_sum[b] += float(touched[b].mean())
                    ncell[b] += 1
                    touched[b][:] = False
                    cnt[b] = 0

    e_now = 0.5 * np.sum(vel * vel) + wca_force(pos, L)[1]
    out = {}
    for b in b_list:
        out[b] = dict(defect=frac_sum[b] / max(1, ncell[b]), ncell=ncell[b],
                      contacts_per_cell=contact_count[b] / max(1, ncell[b]))
    return dict(rho=rho, L=L, N=N, dE=float(abs(e_now - e0) / abs(e0)), b=b_list, res=out)


if __name__ == "__main__":
    dens = [float(x) for x in sys.argv[1:]] or [0.005, 0.01, 0.02, 0.05, 0.10]
    bl = [0.05, 0.10, 0.20, 0.40, 0.80]
    out = []
    print(f"{'rho':>6} {'g=2rho*rc^2':>12} " + "".join(f"{'b='+str(b):>10}" for b in bl))
    print("-" * (20 + 10 * len(bl)))
    for rho in dens:
        r = run(rho, bl)
        g = 2.0 * rho * RC * RC
        row = f"{rho:>6.3f} {g:>12.4f} "
        for b in bl:
            row += f"{r['res'][b]['defect']:>10.4f}"
        print(row)
        out.append(dict(rho=rho, g=g, dE=r["dE"],
                        defect={str(b): r["res"][b]["defect"] for b in bl},
                        contacts_per_cell={str(b): r["res"][b]["contacts_per_cell"] for b in bl}))
    json.dump(out, open("runs/probe05_defect.json", "w"), indent=2)
    print("\n(行=密度, 列=层宽 b; 表值 = 缺陷率 = 层内与任何他粒子逼近过的根比例)")
    print("-> runs/probe05_defect.json")
