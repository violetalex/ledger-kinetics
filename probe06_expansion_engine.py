#!/usr/bin/env python3
"""
probe06_expansion_engine.py —— §2 细胞展开引擎（有限项，可枚举）

依据 `02-cell-expansion.tex:91-182`：

  图 gamma = (A; Gamma_1,...,Gamma_l),  R ⊂ A ⊂ S
  w(gamma) = iota_0 * c^R_I(A) * prod_g [ prod_{B in Gamma_g} c_I(B) tau_I(Gamma_{g-1},B)
                                          * prod_{B<C in Gamma_g} alpha_I(B,C) ]
  sigma(gamma) = (-1)^{sum_g |Gamma_g|}

  恒等式（Def 2.12 + Prop cell:expansion）：
        sum_gamma sigma w K^I_{R,A} = H^I_{R,S}   （精确流的 Dirac）

  因 K^I_{R,A} 是「A 的孤立流」处的 Dirac，而右边是「S 的精确流」处的 Dirac，
  在各点不同的构型上，该恒等式等价于：

        ★ 所有 A ≠ S 的图的带符号权和必须精确为 0 ★

  这就是本脚本检验的东西。它是整个 §2 的承重代数内容，可枚举、可数值判定。

轨迹约定：每个子集 B 走自己的孤立流；不同族的轨迹分别计算（原文 :116-118）。
"""

import itertools
import json
import sys

import numpy as np
from scipy.spatial import cKDTree

from probe01_generation_excess import RC, RC2, wca_force

EPS = RC              # 接触判据阈值


def wca_force_local(x):
    """无周期边界的 WCA 力（子集很小，直接 O(m^2)）。"""
    m = len(x)
    if m < 2:
        return np.zeros_like(x), 0.0
    d = x[:, None, :] - x[None, :, :]
    r2 = (d * d).sum(-1)
    np.fill_diagonal(r2, np.inf)
    r2c = np.maximum(r2, 1e-12)
    coeff = 48.0 * r2c ** -7 - 24.0 * r2c ** -4
    coeff = np.where(r2 < RC2, coeff, 0.0)
    f = (coeff[:, :, None] * d).sum(1)
    pe = float(np.sum(np.where(r2 < RC2, 4.0 * (r2c ** -6 - r2c ** -3) + 1.0, 0.0)) / 2.0)
    return f, pe
DT = 0.002
DMIN = 1.20


# ---------------------------------------------------------------- 子集孤立流
def flow_subset(x0, v0, delta, dt=DT):
    """给定子集的初始 (x,v)，在 [0,delta] 上做孤立演化，返回全程位置轨迹 (n_t, m, 2)。"""
    x = x0.copy()
    v = v0.copy()
    m = len(x)
    traj = [x.copy()]
    if m == 1:
        n = int(round(delta / dt))
        for k in range(1, n + 1):
            traj.append(x0 + v0 * (k * dt))
        return np.array(traj)
    f, _ = wca_force_local(x)
    n = int(round(delta / dt))
    for _ in range(n):
        v += 0.5 * dt * f
        x = x + dt * v
        f, _ = wca_force_local(x)
        v += 0.5 * dt * f
        traj.append(x.copy())
    return np.array(traj)


def min_dist_min(w, z):
    """两条轨迹 w (T,p,2), z (T,q,2) 的最小逐对距离矩阵 (p,q)。"""
    T = min(len(w), len(z))
    diff = w[:T, :, None, :] - z[:T, None, :, :]
    d = np.sqrt((diff ** 2).sum(-1))
    return d.min(axis=0)


def connected(labels, mind):
    """labels 在 mind（标签间隔最小距离矩阵）下是否连通。"""
    n = len(labels)
    if n <= 1:
        return True
    seen = {0}
    stack = [0]
    while stack:
        u = stack.pop()
        for v in range(n):
            if v not in seen and mind[labels[u], labels[v]] <= EPS:
                seen.add(v)
                stack.append(v)
    return len(seen) == n


def set_partitions(items):
    """枚举 items 的全部集合划分。"""
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for part in set_partitions(rest):
        for i in range(len(part)):
            yield part[:i] + [[first] + part[i]] + part[i + 1:]
        yield [[first]] + part


def ordered_groupings(blocks):
    """把 blocks 排成有序的「代」序列（每代是一个非空 block 集合）。"""
    if not blocks:
        yield []
        return
    for perm in itertools.permutations(blocks):
        n = len(perm)
        for cut in itertools.product([0, 1], repeat=n - 1):
            gen = [[perm[0]]]
            for k in range(1, n):
                if cut[k - 1]:
                    gen.append([perm[k]])
                else:
                    gen[-1].append(perm[k])
            yield gen


# ---------------------------------------------------------------- 展开
def expansion_sum(x, v, S, R, delta):
    """返回按 A 分组的带符号权重。"""
    n = len(S)
    idx = {lab: k for k, lab in enumerate(S)}

    # 每个子集的孤立流 + 标签间隔的最小距离矩阵
    trajs = {}
    for r in range(1, n + 1):
        for comb in itertools.combinations(range(n), r):
            trajs[comb] = flow_subset(x[list(comb)], v[list(comb)], delta)

    # ★ 轨迹必须按「具体族」查表，不能压成全局最小距离矩阵：
    #   原文的 tau_I(Gamma,B) 与 c_I(B) 都是针对各自族的孤立流的。
    def gkey(g):
        return tuple(sorted(g))

    def c_I(B):
        t = gkey(B)
        tr = trajs[t]
        m = len(t)
        if m <= 1:
            return True
        md = min_dist_min(tr, tr)
        seen, stack = {0}, [0]
        while stack:
            u = stack.pop()
            for w in range(m):
                if w not in seen and md[u, w] <= EPS:
                    seen.add(w)
                    stack.append(w)
        return len(seen) == m

    def tau_two(G, B):
        return bool(min_dist_min(trajs[gkey(G)], trajs[gkey(B)]).min() <= EPS)

    # 初始（时刻 a）的接触图 → pi_0
    d0 = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1))
    comp = list(range(n))

    def find(i):
        while comp[i] != i:
            comp[i] = comp[comp[i]]
            i = comp[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if d0[i, j] <= EPS:
                comp[find(i)] = find(j)
    blocks = {}
    for i in range(n):
        blocks.setdefault(find(i), []).append(i)
    blocks = list(blocks.values())
    blk_of = {i: k for k, b in enumerate(blocks) for i in b}
    rroots = [idx[r] for r in R]

    tot = {}
    nz = [0]
    for Amask in range(1, 1 << n):
        A = [i for i in range(n) if Amask >> i & 1]
        if not all(r in A for r in rroots):
            continue
        # A 必须是初始块的并：同一块内所有标签的归属位必须一致
        if any(any(((Amask >> j) & 1) != ((Amask >> b0) & 1) for j in b)
               for b in blocks for b0 in [b[0]]):
            continue
        rest = [i for i in range(n) if not (Amask >> i & 1)]

        # c^R_I(A)：R 与 A\R 在末端分离
        if len(A) > len(rroots):
            trA = trajs[tuple(sorted(A))]
            endd = np.sqrt(((trA[-1][:, None, :] - trA[-1][None, :, :]) ** 2).sum(-1))
            iso = all(endd[A.index(i), A.index(j)] > EPS for i in rroots for j in A if j not in rroots)
        else:
            iso = True
        if not iso:
            continue

        s = 0.0
        for part in set_partitions(rest):
            for gens in ordered_groupings(part):
                # iota_0：不同 force group 在时刻 a 相距 > eps
                groups = [A] + [g for gen in gens for g in gen]
                ok = True
                for g1, g2 in itertools.combinations(groups, 2):
                    if any(d0[i, j] <= EPS for i in g1 for j in g2):
                        ok = False
                        break
                if not ok:
                    continue

                w = 1.0
                prev = [A]
                for gen in gens:
                    for B in gen:
                        if not c_I(B):
                            w = 0.0
                            break
                        if not any(tau_two(G, B) for G in prev):
                            w = 0.0
                            break
                    if w == 0.0:
                        break
                    for B, C in itertools.combinations(gen, 2):
                        if tau_two(B, C):
                            w = 0.0
                            break
                    if w == 0.0:
                        break
                    prev = gen
                if w == 0.0:
                    continue
                nz[0] += 1
                sign = (-1) ** sum(len(gen) for gen in gens)
                s += sign * w
        if s != 0.0:
            key = tuple(sorted(A))
            tot[key] = tot.get(key, 0.0) + s
    return tot, nz[0]


# ---------------------------------------------------------------- 抽样
def main():
    N = 600
    rho = 0.30
    L = float(np.sqrt(N / rho))
    rng = np.random.default_rng(0)
    ncand = 6 * N
    cand = rng.random((ncand, 2)) * L
    adj = {}
    for a, b in cKDTree(cand, boxsize=L).query_pairs(DMIN, output_type="ndarray"):
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    banned = np.zeros(ncand, dtype=bool)
    acc = []
    for i in range(ncand):
        if banned[i]:
            continue
        acc.append(i)
        for nb in adj.get(i, []):
            banned[nb] = True
        if len(acc) == N:
            break
    pos = cand[acc].copy()
    vel = rng.normal(scale=1.0, size=(N, 2))
    vel -= vel.mean(0)
    vel *= np.sqrt(2.0 / (vel * vel).mean())

    f, _ = wca_force(pos, L)
    for _ in range(2000):
        vel += 0.5 * DT * f
        pos = (pos + DT * vel) % L
        f, _ = wca_force(pos, L)
        vel += 0.5 * DT * f

    delta = 2.0
    ntr = 0
    nbad = 0
    nbadS = 0
    ncounts = []

    # ★ 必须先找真实遭遇者：随机三点在 δ 内几乎不相遇，测试会退化成恒真
    x0_all, v0_all = pos.copy(), vel.copy()
    p2, vv = pos.copy(), vel.copy()
    f2, _ = wca_force(p2, L)
    partners = []
    for _ in range(int(round(delta / DT))):
        vv += 0.5 * DT * f2
        p2 = (p2 + DT * vv) % L
        f2, _ = wca_force(p2, L)
        vv += 0.5 * DT * f2
        d = p2 - p2[0]
        d -= L * np.round(d / L)
        r = np.sqrt((d * d).sum(1))
        r[0] = np.inf
        for idx in np.where(r <= EPS)[0]:
            if int(idx) not in partners:
                partners.append(int(idx))
    # 末端必须分离（否则 c^R_I 与右侧同时为零，恒等式平凡成立）
    dEnd = p2 - p2[0]
    dEnd -= L * np.round(dEnd / L)
    rEnd = np.sqrt((dEnd * dEnd).sum(1))
    separated = [j for j in partners if rEnd[j] > EPS]
    print(f"根 0 遭遇者 {len(partners)} 个，其中末端已分离的 {len(separated)} 个")

    triples = list(itertools.combinations(separated[:10], 2))[:40]
    for trial, (j, k) in enumerate(triples):
        labs = [0, j, k]
        x = x0_all[labs].copy()
        d = x - x[0]
        d -= L * np.round(d / L)
        x = d
        v = v0_all[labs].copy()
        tot, nzn = expansion_sum(x, v, [0, 1, 2], [0], delta)
        s_others = sum(val for key, val in tot.items() if key != (0, 1, 2))
        s_full = tot.get((0, 1, 2), 0.0)
        ntr += 1
        ncounts.append(nzn)
        if abs(s_others) > 1e-9:
            nbad += 1
            print(f"  trial {trial}: A!=S 残差 = {s_others:+.6f}  明细 {tot}")
        if abs(s_full - 1.0) > 1e-9:
            nbadS += 1
    nc = np.array(ncounts)
    print(f"\n检验 {ntr} 个构型")
    print(f"  阳性对照 非零权重图数: min={nc.min()} median={int(np.median(nc))} max={nc.max()}")
    print(f"     (若恒为 1，则「A!=S 恒为 0」是恒真，测试无信息)")
    print(f"  A != S 带符号权和 = 0 --- 违反 {nbad} 个")
    print(f"  A == S 权重 = 1       --- 违反 {nbadS} 个")
    ok = (nbad == 0 and nbadS == 0 and nc.max() > 3)
    print("  " + ("PASS（含阳性对照）" if ok else "FAIL 或无信息"))


if __name__ == "__main__":
    main()
