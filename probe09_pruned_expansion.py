#!/usr/bin/env python3
"""
probe09_pruned_expansion.py —— 剪枝版 §2 展开，把 |S| 推到 5-6，取 lambda

加速三件事：
  1. 子集孤立流一次性算好，按位掩码索引（2^n 个子集）
  2. tau / c_I / c^R_I / e^R_I 全部预计算成表 -> 每个图 O(1) 判定
  3. 只枚举根粒子的**真实细胞接触分量**（大小 2..6），不对随机三元组做

测量：按 |S'|（外层集合大小）分桶，记录 sum|w| 与带符号和。
lambda_true = sum|w| 随 |S'| 的几何比。
"""

import itertools
import json
import sys
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from probe01_generation_excess import wca_force, RC
from probe06_expansion_engine import EPS, flow_subset, min_dist_min, wca_force_local

DT = 0.002
DMIN = 1.20


# ---------------------------------------------------------------- 表
def build_tables(xs, vs, delta, Rmask):
    n = len(xs)
    full = (1 << n) - 1
    trajs = {}
    for m in range(1, 1 << n):
        comb = [i for i in range(n) if m >> i & 1]
        trajs[m] = flow_subset(xs[comb], vs[comb], delta)

    md = {}
    for m in range(1, 1 << n):
        md[m] = min_dist_min(trajs[m], trajs[m])

    def idx_of(m, i):
        comb = [k for k in range(n) if m >> k & 1]
        return comb.index(i)

    # c_I(B): B 的细胞接触图连通
    conn = {}
    for m in range(1, 1 << n):
        comb = [k for k in range(n) if m >> k & 1]
        s = len(comb)
        if s <= 1:
            conn[m] = True
            continue
        seen, st = {0}, [0]
        while st:
            u = st.pop()
            for w in range(s):
                if w not in seen and md[m][u, w] <= EPS:
                    seen.add(w)
                    st.append(w)
        conn[m] = (len(seen) == s)

    # c^R_I(A): A 的每个细胞接触块都含根
    cIR = {}
    for m in range(1, 1 << n):
        comb = [k for k in range(n) if m >> k & 1]
        s = len(comb)
        seen = set()
        ok = True
        for st0 in range(s):
            if st0 in seen:
                continue
            comp, st = {st0}, [st0]
            while st:
                u = st.pop()
                for w in range(s):
                    if w not in comp and md[m][u, w] <= EPS:
                        comp.add(w)
                        st.append(w)
            seen |= comp
            if not any((Rmask >> comb[u]) & 1 for u in comp):
                ok = False
                break
        cIR[m] = ok

    # e^R_I(A): R 与 A\R 末端分离
    iso = {}
    for m in range(1, 1 << n):
        comb = [k for k in range(n) if m >> k & 1]
        rl = [u for u in range(len(comb)) if (Rmask >> comb[u]) & 1]
        if not rl or len(comb) == len(rl):
            iso[m] = True
            continue
        endd = np.sqrt(((trajs[m][-1][:, None, :] - trajs[m][-1][None, :, :]) ** 2).sum(-1))
        iso[m] = all(endd[u, w] > EPS for u in rl for w in range(len(comb)) if w not in rl)

    # tau[A][B]  (不相交)
    tau = {}
    for a in range(1, 1 << n):
        for b in range(1, 1 << n):
            if a & b:
                continue
            tau[(a, b)] = bool(min_dist_min(trajs[a], trajs[b]).min() <= EPS)

    # pi_0 初始块
    d0 = np.sqrt(((xs[:, None, :] - xs[None, :, :]) ** 2).sum(-1))
    par = list(range(n))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if d0[i, j] <= EPS:
                par[find(i)] = find(j)
    blk = defaultdict(int)
    for i in range(n):
        blk[find(i)] |= 1 << i
    blocks = list(blk.values())

    return dict(trajs=trajs, conn=conn, cIR=cIR, iso=iso, tau=tau, blocks=blocks, n=n, d0=d0)


def mask_partitions(mask):
    """枚举 mask 的全部集合分划，每个分划是 block 掩码的列表。"""
    if mask == 0:
        yield []
        return
    low = mask & (-mask)
    rest = mask ^ low
    for part in mask_partitions(rest):
        for i in range(len(part)):
            yield part[:i] + [part[i] | low] + part[i + 1:]
        yield [low] + part


def ordered_groupings(blocks):
    """blocks 的有序分代。

    ★ Gamma_g 是**无序**集合（原文 :98 "nonempty unordered collection"），
      所以代内不能排列。用规范形去重，否则同代多块时重复计数（曾导致 |S|>=3 全部失败）。
    """
    if not blocks:
        yield []
        return
    seen = set()
    for perm in itertools.permutations(blocks):
        k = len(perm)
        for cut in itertools.product([0, 1], repeat=k - 1):
            gen = [[perm[0]]]
            for t in range(1, k):
                if cut[t - 1]:
                    gen.append([perm[t]])
                else:
                    gen[-1].append(perm[t])
            canon = tuple(tuple(sorted(g)) for g in gen)
            if canon in seen:
                continue
            seen.add(canon)
            yield gen


def expansion_on(Smask, tables, Rmask):
    T = tables
    n = T["n"]
    blocks = [b for b in T["blocks"] if b & Smask]

    out = {}
    nz = 0
    sub = Smask
    A = sub
    while A:
        if (A & Rmask) != Rmask:
            A = (A - 1) & sub
            continue
        # A 必须是 Smask 内初始块的并
        if any((b & Smask) and ((b & Smask) & A) and ((b & Smask) & A) != (b & Smask) for b in blocks):
            A = (A - 1) & sub
            continue
        if not T["cIR"][A] or not T["iso"][A]:
            A = (A - 1) & sub
            continue
        rest = Smask ^ A
        for part in mask_partitions(rest):
            for gens in ordered_groupings(part):
                # iota_0：不同力组在时刻 a 相距 > eps
                groups = [A] + [g for gen in gens for g in gen]
                ok = True
                for g1, g2 in itertools.combinations(groups, 2):
                    bb = g1
                    while bb:
                        i = (bb & -bb).bit_length() - 1
                        cc = g2
                        while cc:
                            j = (cc & -cc).bit_length() - 1
                            if T["d0"][i, j] <= EPS:
                                ok = False
                                break
                            cc ^= 1 << j
                        if not ok:
                            break
                        bb ^= 1 << i
                    if not ok:
                        break
                if not ok:
                    continue
                w = True
                prev = [A]
                for gen in gens:
                    for B in gen:
                        if not T["conn"][B] or not any(T["tau"][(G, B)] for G in prev):
                            w = False
                            break
                    if not w:
                        break
                    for B, C in itertools.combinations(gen, 2):
                        if T["tau"][(B, C)]:
                            w = False
                            break
                    if not w:
                        break
                    prev = gen
                if not w:
                    continue
                nz += 1
                G = sum(len(g) for g in gens)
                rec = out.setdefault(G, [0.0, 0.0])
                rec[0] += (-1) ** G
                rec[1] += 1.0
        A = (A - 1) & sub
    return out, nz


def main():
    rng = np.random.default_rng(7)
    N0, rho = 900, 0.40
    L = float(np.sqrt(N0 / rho))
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
    pos = cand[acc].copy()
    N = len(acc)
    vel = rng.normal(size=(N, 2))
    vel -= vel.mean(0)
    vel *= np.sqrt(2 / (vel ** 2).mean())
    f, _ = wca_force(pos, L)
    for _ in range(2000):
        vel += 0.5 * DT * f
        pos = (pos + DT * vel) % L
        f, _ = wca_force(pos, L)
        vel += 0.5 * DT * f
    print(f"N={N} rho={N/(L*L):.3f}")

    delta = 1.0
    agg = defaultdict(lambda: [0.0, 0.0])
    nfound = defaultdict(int)
    done = 0
    for root in range(N):
        if done >= 25:
            break
        p2, vv = pos.copy(), vel.copy()
        f2, _ = wca_force(p2, L)
        nst = int(round(delta / DT))
        edges = set()
        for _ in range(nst):
            vv += 0.5 * DT * f2
            p2 = (p2 + DT * vv) % L
            f2, _ = wca_force(p2, L)
            vv += 0.5 * DT * f2
            pr = cKDTree(p2, boxsize=L).query_pairs(RC, output_type="ndarray")
            if len(pr):
                edges |= set(map(tuple, np.sort(pr, axis=1)))
        # ★ 必须取「传递连通分量」，不是「直接接触根的粒子」
        adjl = defaultdict(list)
        for a, b in edges:
            adjl[a].append(b)
            adjl[b].append(a)
        comp, st = {root}, [root]
        while st:
            u = st.pop()
            for w in adjl.get(u, []):
                if w not in comp:
                    comp.add(w)
                    st.append(w)
        cl = [root] + [c for c in sorted(comp) if c != root]
        if not (2 <= len(cl) <= 6):
            continue
        labs = cl
        x = pos[labs].copy()
        d = x - x[0]
        d -= L * np.round(d / L)
        x = d
        v = vel[labs].copy()
        n = len(labs)
        T = build_tables(x, v, delta, 1)
        cfg_tot = [0.0]
        # 外层对 S' 求和
        A0 = 0
        blocks = T["blocks"]
        for b in blocks:
            if b & 1:
                A0 |= b
        P = [b for b in blocks if not (b & A0)]
        for m in range(1 << len(P)):
            Sl = A0
            for k in range(len(P)):
                if m >> k & 1:
                    Sl |= P[k]
            out, nz = expansion_on(Sl, T, 1)
            cfg_tot[0] += sum(v[0] for v in out.values())
            sz = bin(Sl).count("1")
            for G, (s, a) in out.items():
                agg[sz][0] += s
                agg[sz][1] += a
        nfound[len(cl)] += 1
        done += 1
        if abs(cfg_tot[0] - 1.0) > 1e-9:
            print(f"  !! root={root} |S|={len(cl)} 外和={cfg_tot[0]:+.4f}")

    print(f"\n完成的构型 {done} 个；团块大小分布 {dict(nfound)}")
    print(f"\n{'|S|':>4} {'signed':>10} {'abs':>9} {'abs 比':>9}")
    print("-" * 36)
    prev = None
    for k in sorted(agg):
        s, a = agg[k]
        ratio = a / prev if prev else float("nan")
        print(f"{k:>4} {s:>10.2f} {a:>9.1f} {ratio:>9.3f}")
        prev = a
    json.dump({str(k): v for k, v in agg.items()}, open("runs/probe09_lambda.json", "w"), indent=2)
    print("\n-> runs/probe09_lambda.json")


if __name__ == "__main__":
    main()
