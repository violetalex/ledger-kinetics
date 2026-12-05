#!/usr/bin/env python3
"""
probe01_generation_excess.py

量具：Boltzmann 把一次相互作用当作「两体、瞬时、独立」。
真实多体系统里，一次相互作用事件还可能是

  (A) FRESH_BINARY  两个单粒子首次接触            <- Boltzmann 描述的就是这个
  (B) CHAINED       已存在的团块吸进另一个粒子/团块 <- 超出 Boltzmann
  (C) MULTIBODY     三个及以上前序分量同时合并     <- 超出 Boltzmann

本脚本在二维 WCA 流体上直接数这三类事件的相对比例 r_g = (B+C)/(A+B+C)，
以及任意时刻「处于 size>=3 团块中的粒子比例」f_3。

这测的不是论文，是**范式的前提**：
  若 r_g ≈ 0 且不随密度增长，Boltzmann 结构上就够，记账式动理学没有市场。
  若 r_g 随密度显著增长，那多出来的这份「代数」就是账本必须携带的东西。

注意：本量具只测「结构事件」，不测任何误差衰减。它给出的是范式是否成立的必要条件，
不是充分条件。见 DESIGN.md §5。
"""

import json
import sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

RC = 2.0 ** (1.0 / 6.0)      # WCA 截断
RC2 = RC * RC
DT = 0.004


# ---------------------------------------------------------------- 力学
def wca_force(pos, L):
    tree = cKDTree(pos, boxsize=L)
    pairs = tree.query_pairs(RC, output_type="ndarray")
    f = np.zeros_like(pos)
    if len(pairs) == 0:
        return f, 0.0
    i, j = pairs[:, 0], pairs[:, 1]
    d = pos[i] - pos[j]
    d -= L * np.round(d / L)          # 最小镜像
    r2 = (d * d).sum(1)
    m = r2 < RC2
    i, j, d, r2 = i[m], j[m], d[m], r2[m]
    if len(r2) == 0:
        return f, 0.0
    r2 = np.maximum(r2, 1e-12)
    # phi = 4(r^-12 - r^-6) + 1 ;  dphi/dr = -48 r^-13 + 24 r^-7
    # F_on_i = -grad phi = (48 r^-14 - 24 r^-8) * (x_i - x_j)
    coeff = 48.0 * r2 ** -7 - 24.0 * r2 ** -4
    fz = coeff[:, None] * d
    np.add.at(f, i, fz)
    np.add.at(f, j, -fz)
    pe = np.sum(4.0 * (r2 ** -6 - r2 ** -3) + 1.0)
    return f, pe


def kinetic_energy(v):
    return 0.5 * np.sum(v * v)


# ---------------------------------------------------------------- 拓扑
def components(pos, L, vel=None, mode="geometric"):
    """
    返回 (label, sizes)。label[i] = 粒子 i 所属连通分量编号。

    mode="geometric" : 边 = |x_i - x_j| < RC            （几何连通）
    mode="encounter" : 边 = 同上 且 正在靠近 d·(v_i-v_j) < 0  （真实遭遇）

    两者之差本身就是信息：几何给出的是「谁挨着谁」，遭遇给出的是「谁真的在换动量」。
    """
    n = len(pos)
    tree = cKDTree(pos, boxsize=L)
    pairs = tree.query_pairs(RC, output_type="ndarray")
    if len(pairs) == 0:
        return np.arange(n), np.ones(n, dtype=int)
    i, j = pairs[:, 0], pairs[:, 1]
    if mode == "encounter":
        assert vel is not None
        d = pos[i] - pos[j]
        d -= L * np.round(d / L)
        dv = vel[i] - vel[j]
        approaching = (d * dv).sum(1) < 0.0
        i, j = i[approaching], j[approaching]
    if len(i) == 0:
        return np.arange(n), np.ones(n, dtype=int)
    r = np.concatenate([i, j])
    c = np.concatenate([j, i])
    g = csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    return lab, np.bincount(lab)


def classify_events(lab_prev, lab_now, sizes_prev):
    """
    对当前每个分量，看它在上一刻被切成几个前序分量，据此分类。
    返回 (n_fresh, n_chained, n_multibody, n_persist)。
    """
    n_fresh = n_chained = n_multi = n_persist = 0
    for c in np.unique(lab_now):
        members = np.where(lab_now == c)[0]
        parts = np.unique(lab_prev[members])
        if len(parts) == 1:
            n_persist += 1
            continue
        partsizes = sizes_prev[parts]
        if len(parts) == 2 and partsizes.max() == 1:
            n_fresh += 1
        else:
            if len(parts) >= 3:
                n_multi += 1
            else:
                n_chained += 1
    return n_fresh, n_chained, n_multi, n_persist


# ---------------------------------------------------------------- 初始化
def init_state(N, L, T0=1.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(np.ceil(np.sqrt(N)))
    a = L / n
    g = (np.arange(n) + 0.5) * a
    X, Y = np.meshgrid(g, g, indexing="ij")
    pos = np.stack([X.ravel(), Y.ravel()], 1)[:N].copy()
    pos += rng.normal(scale=0.02 * a, size=pos.shape)
    pos %= L
    v = rng.normal(size=pos.shape)
    v -= v.mean(0)
    v *= np.sqrt(2.0 * T0 / (v * v).mean())
    return pos, v


# ---------------------------------------------------------------- 主过程
def run(rho, N=2000, n_equil=800, n_prod=3000, cut_every=20, seed=0, T0=1.0,
        mode="geometric"):
    L = np.sqrt(N / rho)
    pos, v = init_state(N, L, T0, seed)
    f, _ = wca_force(pos, L)

    # --- 平衡：速度重标定
    for s in range(n_equil):
        v += 0.5 * DT * f
        pos = (pos + DT * v) % L
        f, _ = wca_force(pos, L)
        v += 0.5 * DT * f
        if (s + 1) % 50 == 0:
            v -= v.mean(0)
            v *= np.sqrt(2.0 * T0 / (v * v).mean())

    lab, sizes = components(pos, L, v, mode)

    counts = dict(fresh=0, chained=0, multi=0, persist=0)
    size_hist = {}
    f3_sum = 0.0
    n_cut = 0
    e_drift = []

    e0 = kinetic_energy(v)
    pe0 = wca_force(pos, L)[1]

    for s in range(n_prod):
        v += 0.5 * DT * f
        pos = (pos + DT * v) % L
        f, pe = wca_force(pos, L)
        v += 0.5 * DT * f

        if (s + 1) % cut_every == 0:
            lab_new, sizes_new = components(pos, L, v, mode)
            nf, nc, nm, npp = classify_events(lab, lab_new, sizes)
            counts["fresh"] += nf
            counts["chained"] += nc
            counts["multi"] += nm
            counts["persist"] += npp

            for sz in sizes_new[sizes_new >= 2]:
                size_hist[int(sz)] = size_hist.get(int(sz), 0) + 1
            f3_sum += float(sizes_new[sizes_new >= 3].sum()) / N
            n_cut += 1

            lab, sizes = lab_new, sizes_new
            e_drift.append(abs((kinetic_energy(v) + pe) - (e0 + pe0)) / max(1.0, abs(e0 + pe0)))

    tot = counts["fresh"] + counts["chained"] + counts["multi"]
    r_g = (counts["chained"] + counts["multi"]) / tot if tot else float("nan")
    return dict(
        rho=rho, N=N, L=float(L), n_events=tot,
        fresh=counts["fresh"], chained=counts["chained"], multi=counts["multi"],
        r_g=float(r_g),
        f3_mean=float(f3_sum / max(1, n_cut)),
        mean_comp_size=float(np.average(list(size_hist.keys()), weights=list(size_hist.values()))) if size_hist else 1.0,
        max_comp_size=int(max(size_hist)) if size_hist else 1,
        n_cuts=n_cut,
        energy_rel_drift_max=float(max(e_drift)) if e_drift else float("nan"),
        size_hist=size_hist,
    )


if __name__ == "__main__":
    dens = [float(x) for x in sys.argv[1:]] or [0.05, 0.30, 0.60]
    out = []
    print(f"{'eta':>6} {'rho':>6} | {'geo r_g':>8} {'geo f3':>7} {'geoSz':>7} | "
          f"{'enc r_g':>8} {'enc f3':>7} {'encSz':>7} {'maxSz':>6} | {'dE/E':>9}")
    print("-" * 96)
    for rho in dens:
        rg = run(rho, mode="geometric")
        re_ = run(rho, mode="encounter")
        rec = dict(rho=rho, eta=rho * np.pi / 4.0, geometric=rg, encounter=re_)
        out.append(rec)
        print(f"{rec['eta']:>6.3f} {rho:>6.2f} | {rg['r_g']:>8.3f} {rg['f3_mean']:>7.4f} "
              f"{rg['mean_comp_size']:>7.3f} | {re_['r_g']:>8.3f} {re_['f3_mean']:>7.4f} "
              f"{re_['mean_comp_size']:>7.3f} {re_['max_comp_size']:>6d} | "
              f"{re_['energy_rel_drift_max']:>9.2e}")
    with open("runs/probe01_generation_excess.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print("\n(eta = rho*pi/4, packing fraction;  r_g = beyond-binary fraction of events)")
    print("-> runs/probe01_generation_excess.json")
