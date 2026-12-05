#!/usr/bin/env python3
"""
probe08_lambda_from_expansion.py —— 从真实的 §2 展开里取 lambda

对每个图 gamma 记录
  G = sum_g |Gamma_g|   （总力组数，= 代内的横向宽度之和）
  ell = 代数
  sigma*w

然后看：
  (a) 带符号质量按 G 的分布（应相消，总量 = delta_{A*}）
  (b) 绝对质量 sum|w| 按 G 的几何比  ->  这就是 lambda 的经验值
  (c) 同样按 ell 分桶
"""

import itertools
import json
import sys

import numpy as np
from scipy.spatial import cKDTree

from probe01_generation_excess import wca_force, RC
from probe06_expansion_engine import (EPS, flow_subset, min_dist_min,
                                     set_partitions, ordered_groupings)

DT = 0.002
DMIN = 1.20


def bucket_expansion(xs, vs, R, delta):
    """返回 {(G, ell): [signed, abs]} 与 nz 计数。"""
    n = len(xs)
    trajs = {}
    for r in range(1, n + 1):
        for comb in itertools.combinations(range(n), r):
            trajs[comb] = flow_subset(xs[list(comb)], vs[list(comb)], delta)

    def gk(g):
        return tuple(sorted(g))

    def cI(B):
        t = gk(B)
        if len(t) <= 1:
            return True
        md = min_dist_min(trajs[t], trajs[t])
        seen, st = {0}, [0]
        while st:
            u = st.pop()
            for w in range(len(t)):
                if w not in seen and md[u, w] <= EPS:
                    seen.add(w); st.append(w)
        return len(seen) == len(t)

    def cIR(A):
        t = gk(A)
        m = len(t)
        md = min_dist_min(trajs[t], trajs[t])
        seen = set()
        for s in range(m):
            if s in seen:
                continue
            comp, st = {s}, [s]
            while st:
                u = st.pop()
                for w in range(m):
                    if w not in comp and md[u, w] <= EPS:
                        comp.add(w); st.append(w)
            seen |= comp
            if not any(t[u] in R for u in comp):
                return False
        return True

    def tau(G, B):
        return bool(min_dist_min(trajs[gk(G)], trajs[gk(B)]).min() <= EPS)

    d0 = np.sqrt(((xs[:, None, :] - xs[None, :, :]) ** 2).sum(-1))
    par = list(range(n))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if d0[i, j] <= EPS:
                par[find(i)] = find(j)
    blk = {}
    for i in range(n):
        blk.setdefault(find(i), []).append(i)
    blk = [sorted(b) for b in blk.values()]

    out = {}
    nz = 0
    for Am in range(1, 1 << n):
        A = [i for i in range(n) if Am >> i & 1]
        if not all(r in A for r in R):
            continue
        if any(any(((Am >> j) & 1) != ((Am >> b[0]) & 1) for j in b) for b in blk):
            continue
        if not cIR(A):
            continue
        rest = [i for i in range(n) if not (Am >> i & 1)]
        if len(A) > len(R):
            trA = trajs[tuple(sorted(A))]
            endd = np.sqrt(((trA[-1][:, None, :] - trA[-1][None, :, :]) ** 2).sum(-1))
            if not all(endd[A.index(i), A.index(j)] > EPS for i in R for j in A if j not in R):
                continue
        for part in set_partitions(rest):
            for gens in ordered_groupings(part):
                groups = [A] + [g for gen in gens for g in gen]
                if any(any(d0[i, j] <= EPS for i in g1 for j in g2)
                       for g1, g2 in itertools.combinations(groups, 2)):
                    continue
                w = 1.0
                prev = [A]
                for gen in gens:
                    for B in gen:
                        if not cI(B) or not any(tau(Gg, B) for Gg in prev):
                            w = 0.0; break
                    if w == 0.0:
                        break
                    if any(tau(B, C) for B, C in itertools.combinations(gen, 2)):
                        w = 0.0; break
                    if w == 0.0:
                        break
                    prev = gen
                if w == 0.0:
                    continue
                nz += 1
                G = sum(len(g) for g in gens)
                ell = len(gens)
                key = (G, ell)
                rec = out.setdefault(key, [0.0, 0.0])
                rec[0] += (-1) ** G
                rec[1] += 1.0
    return out, nz


def main():
    rng = np.random.default_rng(3)
    N0, rho = 800, 0.40
    L = float(np.sqrt(N0 / rho))
    nc = 8 * N0
    cand = rng.random((nc, 2)) * L
    adj = {}
    for a, b in cKDTree(cand, boxsize=L).query_pairs(DMIN, output_type="ndarray"):
        adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    ban = np.zeros(nc, bool); acc = []
    for i in range(nc):
        if ban[i]:
            continue
        acc.append(i)
        for nb in adj.get(i, []):
            ban[nb] = True
        if len(acc) == N0:
            break
    pos = cand[acc].copy(); N = len(acc)
    vel = rng.normal(size=(N, 2)); vel -= vel.mean(0); vel *= np.sqrt(2 / (vel ** 2).mean())
    f, _ = wca_force(pos, L)
    for _ in range(2000):
        vel += 0.5 * DT * f; pos = (pos + DT * vel) % L
        f, _ = wca_force(pos, L); vel += 0.5 * DT * f

    delta = 1.0
    x0, v0 = pos.copy(), vel.copy()
    triples = []
    for root in range(0, 80):
        p2, vv = pos.copy(), vel.copy(); f2, _ = wca_force(p2, L); part = []
        for _ in range(int(round(delta / DT))):
            vv += 0.5 * DT * f2; p2 = (p2 + DT * vv) % L
            f2, _ = wca_force(p2, L); vv += 0.5 * DT * f2
            d = p2 - p2[root]; d -= L * np.round(d / L)
            r = np.sqrt((d * d).sum(1)); r[root] = np.inf
            for idx in np.where(r <= RC)[0]:
                if int(idx) not in part:
                    part.append(int(idx))
        dE = p2 - p2[root]; dE -= L * np.round(dE / L)
        rE = np.sqrt((dE * dE).sum(1))
        sep = [j for j in part if rE[j] > RC]
        for j, k in itertools.combinations(sep[:5], 2):
            triples.append((root, j, k))
        if len(triples) >= 40:
            break

    agg = {}
    nztot = 0
    for root, j, k in triples[:30]:
        labs = [root, j, k]
        x = x0[labs].copy(); d = x - x[0]; d -= L * np.round(d / L); x = d
        v = v0[labs].copy()
        out, nz = bucket_expansion(x, v, [0], delta)
        nztot += nz
        for key, (s, a) in out.items():
            r = agg.setdefault(key, [0.0, 0.0])
            r[0] += s; r[1] += a

    print(f"构型数 {len(triples[:30])}  平均非零图 {nztot/max(1,len(triples[:30])):.2f}")
    print(f"\n{'G':>3} {'ell':>4} {'signed':>10} {'abs':>8} {'abs/prev(G)':>12}")
    print("-" * 42)
    prevG, prevA = None, None
    for (G, ell) in sorted(agg):
        s, a = agg[(G, ell)]
        ratio = (a / prevA) if (prevG is not None and G == prevG + 1 and prevA > 0) else float("nan")
        print(f"{G:>3} {ell:>4} {s:>10.3f} {a:>8.1f} {ratio:>12.3f}")
        prevG, prevA = G, a
    json.dump({str(k): v for k, v in agg.items()}, open("runs/probe08_buckets.json", "w"), indent=2)
    print("\n-> runs/probe08_buckets.json")


if __name__ == "__main__":
    main()
