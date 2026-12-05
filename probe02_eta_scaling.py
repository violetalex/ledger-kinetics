#!/usr/bin/env python3
"""
probe02_eta_scaling.py  (v2)

J2 的本体：Boltzmann 误差能不能按 eta 干净展开。

设计（四处都容易做错，逐条）：

1) 不需要 Boltzmann 求解器。rho -> 0 的极限就是 Boltzmann 预言，
   偏差 = rho 的 Richardson 外推残差。

2) 按 **tau = rho*t** 对齐，不按逐帧穿越计数。
   稀薄极限下 nu = rho * 2*r_c * <|g|>，<|g|> 与密度无关，故 tau 相同 <=> 碰撞数相同。
   （v1 用穿越计数，被逐帧抖动虚增，高密度端偏大 —— 已废弃。）

3) 能量必须按 **总能量** 判，不能只判动能。NVE 里动能本来就随势能合法涨落。
   （v1 只判动能，误报 2e-2 漂移，实际总能量漂 5.8e-6。）

4) 观测量在分子混沌下必须严格为零：
   - A = <vx^2> - <vy^2>：双流初值的各向异性，弛豫到 0。
   - kappa = <v_i·v_j>_接触 / <v^2>：初值速度与位置独立 => 严格为 0。

⚠ 本探针不测代际分解（C_1/C_2），只测总误差的 eta 标度。
"""

import json
import sys
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from probe01_generation_excess import RC, wca_force

DT = 0.002
DMIN = 1.0
MEAN_G = 2.688          # 2D 相对速率期望（见 DESIGN.md）；仅用于打印交叉核对


def init_homogeneous(N, L, u, Tth, seed=0):
    rng = np.random.default_rng(seed)
    ncand = int(6 * N)
    cand = rng.random((ncand, 2)) * L
    tree = cKDTree(cand, boxsize=L)
    pairs = tree.query_pairs(DMIN, output_type="ndarray")
    adj = defaultdict(list)
    for a, b in pairs:
        adj[a].append(b)
        adj[b].append(a)
    banned = np.zeros(ncand, dtype=bool)
    accepted = []
    for i in range(ncand):
        if banned[i]:
            continue
        accepted.append(i)
        for nb in adj[i]:
            banned[nb] = True
        if len(accepted) == N:
            break
    if len(accepted) < N:
        raise RuntimeError(f"only placed {len(accepted)}/{N}; L={L:.1f}")

    pos = cand[accepted].copy()
    sign = rng.choice([-1.0, 1.0], size=N)
    vel = np.empty((N, 2))
    vel[:, 0] = sign * u
    vel[:, 1] = 0.0
    vel += rng.normal(scale=np.sqrt(Tth), size=(N, 2))
    vel -= vel.mean(0)
    return pos, vel


def contacts(pos, L):
    return cKDTree(pos, boxsize=L).query_pairs(RC, output_type="ndarray")


def observables(pos, vel, L):
    cp = contacts(pos, L)
    A = float(np.mean(vel[:, 0] ** 2) - np.mean(vel[:, 1] ** 2))
    kap = float(np.mean(np.sum(vel[cp[:, 0]] * vel[cp[:, 1]], axis=1))) if len(cp) else 0.0
    kap /= float(np.mean(np.sum(vel ** 2, axis=1))) + 1e-30
    return A, kap, len(cp)


def run(rho, N=2000, u=2.0, Tth=0.3, tau_max=0.8, seed=0, cut_every=20, DT_=None,
        t_ref=0.2):
    dt = DT_ if DT_ is not None else DT
    L = float(np.sqrt(N / rho))
    pos, vel = init_homogeneous(N, L, u, Tth, seed)
    f, pe = wca_force(pos, L)
    e0 = 0.5 * np.sum(vel * vel) + pe

    prev = set(map(tuple, np.sort(contacts(pos, L), axis=1)))
    last_t = {}
    n_cross = 0
    t_target = tau_max / rho
    n_steps = int(np.ceil(t_target / dt))

    A0, k0, nc0 = observables(pos, vel, L)
    rec = [[0.0, 0.0, A0, k0, nc0]]   # 列: 0=rho*t, 1=每粒子碰撞数, 2=A, 3=kappa, 4=接触对数
    sumA = 0.0
    sumK = 0.0
    n_obs = 0
    step = 0
    while step < n_steps:
        vel += 0.5 * dt * f
        pos = (pos + dt * vel) % L
        f, pe = wca_force(pos, L)
        vel += 0.5 * dt * f
        step += 1
        if step % cut_every == 0:
            t_now = step * dt
            cp = contacts(pos, L)                      # 只建一次树，双用
            cur = set(map(tuple, np.sort(cp, axis=1))) if len(cp) else set()
            # 不应期过滤：只在离开接触超过 t_ref 后才算一次新碰撞（杀逐帧抖动）
            for p in cur - prev:
                if t_now - last_t.get(p, -1e9) > t_ref:
                    last_t[p] = t_now
                    n_cross += 1
            prev = cur
            A = float(np.mean(vel[:, 0] ** 2) - np.mean(vel[:, 1] ** 2))
            kap = float(np.mean(np.sum(vel[cp[:, 0]] * vel[cp[:, 1]], axis=1))) if len(cp) else 0.0
            kap /= float(np.mean(np.sum(vel ** 2, axis=1))) + 1e-30
            sumA += A
            sumK += kap
            n_obs += 1
            # 两个时间坐标都存：rho*t（保留 Enskog 速度修正）与实测碰撞数（吸收掉它）
            rec.append([rho * t_now, 2.0 * n_cross / N, A, kap, len(cp)])

    e_now = 0.5 * np.sum(vel * vel) + wca_force(pos, L)[1]
    t_tot = step * dt
    nu_meas = float(2.0 * n_cross / N / t_tot) if t_tot > 0 else 0.0
    return dict(rho=rho, L=L, N=N, steps=step, tau_max=tau_max,
                energy_drift=float(abs(e_now - e0) / abs(e0)),
                n_coll_per_particle=float(2.0 * n_cross / N),
                nu_meas=nu_meas,
                # 交叉核对：nu/rho 应跨密度近似常数（稀薄极限 nu = rho*2*rc*<|g|>）
                nu_over_rho=float(nu_meas / rho) if rho > 0 else float("nan"),
                A_bar=float(sumA / max(1, n_obs)),
                kappa_bar=float(sumK / max(1, n_obs)),
                series=rec)


def at_tau(series, tstar, col=0):
    """col=0 按 rho*t 取；col=1 按每粒子碰撞数取。"""
    arr = np.array(series)
    t = arr[:, col]
    if tstar > t[-1]:
        return None
    return tuple(float(np.interp(tstar, t, arr[:, k])) for k in (2, 3, 4))


if __name__ == "__main__":
    dens = [float(x) for x in sys.argv[1:]] or [0.02, 0.04, 0.08, 0.16]
    taus = [0.2, 0.4, 0.6, 0.8]     # 单位 rho*t
    res = []
    for rho in dens:
        r = run(rho)
        res.append(r)
        print(f"rho={rho:<6.3f} steps={r['steps']:<6d} dE={r['energy_drift']:.2e}  "
              f"nu/rho={r['nu_over_rho']:.4f}", flush=True)

    print("\n=== 交叉核对：实测碰撞率/密度（稀薄极限应为常数 ~6.03）===")
    for r in res:
        print(f"  rho={r['rho']:.3f}  nu/rho={r['nu_over_rho']:.4f}  "
              f"(ratio to 6.03: {r['nu_over_rho']/6.03:.3f})")

    for name, idx in (("A", 0), ("kappa", 1)):
        print(f"\n=== {name}(tau) ===")
        print("  tau " + "".join(f"{rho:>11.3f}" for rho in dens))
        print("-" * (6 + 11 * len(dens)))
        for ts in taus:
            row = f"{ts:>5.2f}"
            for r in res:
                v = at_tau(r["series"], ts)
                row += f"{v[idx]:>11.5f}" if v else f"{'--':>11}"
            print(row)

    json.dump(res, open("runs/probe02_eta_scaling.json", "w"), indent=2)
    print("\n-> runs/probe02_eta_scaling.json")
