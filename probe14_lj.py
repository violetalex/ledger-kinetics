#!/usr/bin/env python3
"""
probe14_lj.py —— 带吸引尾的 LJ：深度 0 (DSMC) vs 真值 (MD)

动机：WCA 纯排斥时 DSMC 在整个扫描范围内够用（probe13）。吸引势是唯一还没排除的方向：
DSMC 的碰撞算符只认散射，**没有平均场、没有成簇**。

观测量（都必须与位置无关，否则 DSMC 无法表示）：
  KE  = 每粒子平均动能        —— NVE 下若成簇，PE 变负 => KE 上升，DSMC 不会
  A   = <vx^2> - <vy^2>      —— 双流弛豫

势：截断 LJ，sigma=1, rc=2.5, 平移使 V(rc)=0
    V(r) = 4(r^-12 - r^-6) - V0,  V0 = 4(rc^-12 - rc^-6)   (< 0)
"""

import json
import sys
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

DT = 0.002
DMIN = 1.30
SIG = 1.0
RCJJ = 2.5


def Vlj(r):
    if r >= RCJJ:
        return 0.0
    r2 = r * r
    return 4.0 * (r2 ** -6 - r2 ** -3) - 4.0 * (RCJJ ** -12 - RCJJ ** -6)


def build_chi(nb=40, ng=16, gmin=0.3, gmax=2.5):
    bs = np.linspace(1e-6, RCJJ * 0.999, nb)
    gs = np.linspace(gmin, gmax, ng)
    tab = np.zeros((nb, ng))
    for i, b in enumerate(bs):
        for j, g in enumerate(gs):
            tab[i, j] = deflection(b, g)
    return bs, gs, tab


def deflection(b, g, nu=1200):
    """散射积分，χ = π − 2∫_0^{u_max} du / √(1 − u² − 4V(b/u)/g²)，u = b/r。

    ★ 转向点 u_max = b/r_min 对**吸引势**可 > 1（r_min < b，粒子被拉进比冲击参数更近处）。
      扫描范围必须覆盖到排斥核，否则把 b≳1 误判成「无转向」返回 0。
      只对散射取第一个根；有界轨道（orbiting）不在本表范围，g 足够大时无此问题。
    """
    if b >= RCJJ or b <= 1e-12:
        return 0.0 if b >= RCJJ else np.pi

    def root(u):
        return 1.0 - u * u - 4.0 * Vlj(b / u) / (g * g)

    # 从很小 u 扫到 u=UMAX（对应 r = b/UMAX 进入排斥核）
    UMAX = 4.0
    us = np.linspace(1e-6, UMAX, 6000)
    vals = np.array([root(u) for u in us])
    neg = np.where(vals <= 0)[0]
    if len(neg) == 0:
        return 0.0            # 无转向（高速掠过）
    k = neg[0]
    lo, hi = (us[k - 1] if k > 0 else 1e-9), us[k]
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if root(mid) > 0:
            lo = mid
        else:
            hi = mid
    umax = 0.5 * (lo + hi)
    # u = umax*sin(t) 消掉 u_max 处平方根奇点
    t = np.linspace(0.0, np.pi / 2, nu)
    u = umax * np.sin(t)
    du = umax * np.cos(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = 1.0 - u ** 2 - 4.0 * np.array([Vlj(b / uu) if uu > 0 else 0.0 for uu in u]) / (g * g)
    val = np.maximum(val, 1e-16)
    f = du / np.sqrt(val)
    f[~np.isfinite(f)] = 0.0
    return float(np.pi - 2.0 * np.trapezoid(f, t))


def lj_force(pos, L):
    tree = cKDTree(pos, boxsize=L)
    pr = tree.query_pairs(RCJJ, output_type="ndarray")
    f = np.zeros_like(pos)
    if len(pr) == 0:
        return f, 0.0
    i, j = pr[:, 0], pr[:, 1]
    d = pos[i] - pos[j]
    d -= L * np.round(d / L)
    r2 = (d * d).sum(1)
    m = r2 < RCJJ * RCJJ
    i, j, d, r2 = i[m], j[m], d[m], r2[m]
    r2 = np.maximum(r2, 1e-12)
    coeff = 48.0 * r2 ** -7 - 24.0 * r2 ** -4
    fz = coeff[:, None] * d
    np.add.at(f, i, fz)
    np.add.at(f, j, -fz)
    pe = float(np.sum(4.0 * (r2 ** -6 - r2 ** -3) - 4.0 * (RCJJ ** -12 - RCJJ ** -6)))
    return f, pe


def dsmc_step(vel, dt, rho, rng, bs, gs, tab, n_try):
    N = len(vel)
    i = rng.integers(0, N, n_try)
    j = rng.integers(0, N, n_try)
    m = i != j
    i, j = i[m], j[m]
    gv = vel[i] - vel[j]
    g = np.linalg.norm(gv, axis=1)
    ok = g > 1e-9
    i, j, gv, g = i[ok], j[ok], gv[ok], g[ok]
    acc = rng.random(len(g)) < np.minimum(g / gs[-1], 1.0)
    i, j, gv, g = i[acc], j[acc], gv[acc], g[acc]
    if len(i) == 0:
        return 0
    b = RCJJ * rng.random(len(i))          # 2D: dσ = db ⇒ b 均匀
    bi = np.clip((b / RCJJ * (len(bs) - 1) / 0.999).astype(int), 0, len(bs) - 1)
    gi = np.clip(((g - gs[0]) / (gs[-1] - gs[0]) * (len(gs) - 1)).astype(int), 0, len(gs) - 1)
    chi = tab[bi, gi]
    sign = rng.choice([-1.0, 1.0], size=len(i))
    ang = sign * chi
    ca, sa = np.cos(ang), np.sin(ang)
    gn = np.stack([gv[:, 0] * ca - gv[:, 1] * sa, gv[:, 0] * sa + gv[:, 1] * ca], 1)
    dv = 0.5 * (gn - gv)
    vel[i] += dv
    vel[j] -= dv
    return len(i)


def main():
    rho = float(sys.argv[1]) if len(sys.argv) > 1 else 0.40
    T0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.80
    N = 800
    L = float(np.sqrt(N / rho))
    rng = np.random.default_rng(11)
    print(f"构建 LJ 散射表 (rc={RCJJ}) ...", flush=True)
    bs, gs, tab = build_chi()
    print(f"  chi(b->0,g=1)={deflection(1e-3,1.0):.3f}  chi(b->rc,g=1)={deflection(RCJJ*0.99,1.0):.4f}")
    np.savez("runs/chi_lj.npz", bs=bs, gs=gs, tab=tab)

    nc = 10 * N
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
    N = len(acc)
    vel = rng.normal(scale=np.sqrt(T0), size=(N, 2))
    vel -= vel.mean(0)

    # --- 恒温预平衡（Berendsen）---
    f, pe = lj_force(pos, L)
    for s in range(3000):
        vel += 0.5 * DT * f
        pos = (pos + DT * vel) % L
        f, pe = lj_force(pos, L)
        vel += 0.5 * DT * f
        if s % 20 == 0:
            Tcur = (vel ** 2).mean() / 2
            vel *= np.sqrt(1 + 0.05 * (T0 / max(Tcur, 1e-9) - 1))
            vel -= vel.mean(0)
    ke_eq = 0.5 * (vel ** 2).sum() / N
    u_eq = pe / N
    print(f"平衡后: KE/粒子={ke_eq:.4f}  PE/粒子={u_eq:.4f}  (T0={T0}, rho={rho:.2f})")

    # --- 双流扰动 + NVE ---
    vel = vel.copy()
    sgn = np.where(rng.random(N) < 0.5, -1.0, 1.0)
    vel[:, 0] += sgn * 1.2
    e_tot = 0.5 * (vel ** 2).sum() + pe

    d = np.load("runs/chi_lj.npz")
    rng2 = np.random.default_rng(77)
    vd = vel.copy()                    # 同初值速度
    r_test = 3.0
    vtmp = vd.copy()
    ncol = 0
    for _ in range(300):
        ncol += dsmc_step(vtmp, DT, rho, rng2, d["bs"], d["gs"], d["tab"],
                          n_try=int(0.5 * N * rho * 2 * RCJJ * r_test * DT) + 1)
    print(f"  DSMC 试跑碰撞率/粒子 = {2*ncol/N/(300*DT):.3f}")

    print(f"\n{'t':>5} {'KE/N(MD)':>9} {'KE/N(DSMC)':>10} {'A_MD':>8} {'A_DSMC':>8} {'PE/N':>8}")
    nt = int(0.5 * N * rho * 2 * RCJJ * 2.2 * DT) + 1
    out = []
    for blk in range(8):
        for _ in range(250):
            vel += 0.5 * DT * f
            pos = (pos + DT * vel) % L
            f, pe = lj_force(pos, L)
            vel += 0.5 * DT * f
            dsmc_step(vd, DT, rho, rng2, d["bs"], d["gs"], d["tab"], n_try=nt)
        t = (blk + 1) * 250 * DT
        kem = 0.5 * (vel ** 2).sum() / N
        ked = 0.5 * (vd ** 2).sum() / N
        Am = float(np.mean(vel[:, 0] ** 2) - np.mean(vel[:, 1] ** 2))
        Ad = float(np.mean(vd[:, 0] ** 2) - np.mean(vd[:, 1] ** 2))
        print(f"{t:>5.1f} {kem:>9.4f} {ked:>10.4f} {Am:>8.4f} {Ad:>8.4f} {pe/N:>8.4f}")
        out.append(dict(t=t, KE_MD=kem, KE_DSMC=ked, A_MD=Am, A_DSMC=Ad, PE=pe / N))
    e1 = 0.5 * (vel ** 2).sum() + pe
    print(f"\nMD 总能量漂移 {abs(e1-e_tot)/abs(e_tot):.2e}")
    json.dump(out, open("runs/probe14_lj.json", "w"), indent=2)


if __name__ == "__main__":
    main()
