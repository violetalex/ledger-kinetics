#!/usr/bin/env python3
"""
probe07_full_expansion.py —— §2 完整展开的正确检验

依据 `02-cell-expansion.tex:159-182`：

    H^I_{R,S} = sum_{U ⊂ P} K^I_{R, A0 ∪ U}
    K^I_{R,A0∪U} = sum_{V ⊂ U} (-1)^{|U|-|V|} H^I_{R,A0∪V}

而 Def 2.12 把 K 表示为图的带符号和：

    K^I_{R,S'} = sum_{gamma on (R,S')} sigma(gamma) w_I(gamma) H^I_{R,A(gamma)}

把两层代进去，右边是「各 A 处 Dirac」的带符号叠加，左边是 H^I_{R,S}。
而 §2 的根分解（:188-198）说：恰好一个 A 的两个指示函数非零。
所以左边 = H^I_{R,A*}，A* = R 在细胞接触图里的连通分量。

⇒ **正确的检验**（这是判据，不是猜测）：

        sum over (S' , gamma)  of  sigma w     必须在 A = A* 处等于 1，
                                                在其余所有 A 处等于 0。

probe06 漏了外层对 S' 的求和，所以测的 $A != S$ 判据作废。
"""

import itertools
import sys

import numpy as np

from probe06_expansion_engine import (
    EPS, flow_subset, min_dist_min, set_partitions, ordered_groupings, wca_force_local,
)


def cell_contact(xs, vs, delta):
    """完整 S-流下的两两「层内最小距离」矩阵。"""
    tr = flow_subset(xs, vs, delta)
    return min_dist_min(tr, tr)


def exact_component(xs, vs, delta, r):
    """A* : R={r} 在细胞接触图里的连通分量（局部下标集合）。"""
    md = cell_contact(xs, vs, delta)
    n = len(xs)
    seen, stack = {r}, [r]
    while stack:
        u = stack.pop()
        for w in range(n):
            if w not in seen and md[u, w] <= EPS:
                seen.add(w)
                stack.append(w)
    return frozenset(seen)


def expansion_on(xs, vs, R, delta):
    """在给定的标签宇宙上枚举全部图，返回 {A(局部 frozenset) : 带符号权和}。"""
    n = len(xs)
    trajs = {}
    for r in range(1, n + 1):
        for comb in itertools.combinations(range(n), r):
            trajs[comb] = flow_subset(xs[list(comb)], vs[list(comb)], delta)

    def gkey(g):
        return tuple(sorted(g))

    def c_I(B):
        t = gkey(B)
        if len(t) <= 1:
            return True
        md = min_dist_min(trajs[t], trajs[t])
        seen, stack = {0}, [0]
        while stack:
            u = stack.pop()
            for w in range(len(t)):
                if w not in seen and md[u, w] <= EPS:
                    seen.add(w)
                    stack.append(w)
        return len(seen) == len(t)

    def tau_two(G, B):
        return bool(min_dist_min(trajs[gkey(G)], trajs[gkey(B)]).min() <= EPS)

    def c_I_R(A):
        """c^R_I(A) = A 的细胞接触连通块的**每一个**都含根。
        ★ 注意这不是末端分离（那是 H 里的 e^R_I）。"""
        t = gkey(A)
        m = len(t)
        md = min_dist_min(trajs[t], trajs[t])
        seen = set()
        for s in range(m):
            if s in seen:
                continue
            comp, stack = {s}, [s]
            while stack:
                u = stack.pop()
                for w in range(m):
                    if w not in comp and md[u, w] <= EPS:
                        comp.add(w)
                        stack.append(w)
            seen |= comp
            if not any(t[u] in R for u in comp):
                return False
        return True

    d0 = np.sqrt(((xs[:, None, :] - xs[None, :, :]) ** 2).sum(-1))
    # pi_0 : 时刻 a 的初始接触块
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
    blocks = {}
    for i in range(n):
        blocks.setdefault(find(i), []).append(i)
    blocks = [sorted(b) for b in blocks.values()]

    out = {}
    nz = [0]
    for Amask in range(1, 1 << n):
        A = [i for i in range(n) if Amask >> i & 1]
        if not all(r in A for r in R):
            continue
        if any(any(((Amask >> j) & 1) != ((Amask >> b[0]) & 1) for j in b) for b in blocks):
            continue                        # A 必须是初始块的并
        rest = [i for i in range(n) if not (Amask >> i & 1)]

        # c^R_I(A) : A 的每个细胞接触连通块都含根
        if not c_I_R(A):
            continue
        # e^R_I(A) : R 与 A\R 在末端分离（含在 H 里，是 Dirac 可定义的前提）
        if len(A) > len(R):
            trA = trajs[tuple(sorted(A))]
            endd = np.sqrt(((trA[-1][:, None, :] - trA[-1][None, :, :]) ** 2).sum(-1))
            if not all(endd[A.index(i), A.index(j)] > EPS
                       for i in R for j in A if j not in R):
                continue

        s = 0.0
        for part in set_partitions(rest):
            for gens in ordered_groupings(part):
                groups = [A] + [g for gen in gens for g in gen]
                if any(any(d0[i, j] <= EPS for i in g1 for j in g2)
                       for g1, g2 in itertools.combinations(groups, 2)):
                    continue                # iota_0
                w = 1.0
                prev = [A]
                for gen in gens:
                    for B in gen:
                        if not c_I(B) or not any(tau_two(G, B) for G in prev):
                            w = 0.0
                            break
                    if w == 0.0:
                        break
                    if any(tau_two(B, C) for B, C in itertools.combinations(gen, 2)):
                        w = 0.0
                        break
                    if w == 0.0:
                        break
                    prev = gen
                if w == 0.0:
                    continue
                nz[0] += 1
                s += (-1) ** sum(len(g) for g in gens)
        if s != 0.0:
            out[frozenset(A)] = out.get(frozenset(A), 0.0) + s
    return out, nz[0]


def full_check(labels, x_all, v_all, R_local, delta):
    """补上外层对 S' 的求和，与 A* 处 Dirac 对比。"""
    n = len(labels)
    xs, vs = x_all[labels], v_all[labels]

    # 外层 S' 遍历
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
    blk = {}
    for i in range(n):
        blk.setdefault(find(i), []).append(i)
    blk = [sorted(b) for b in blk.values()]
    A0 = sorted({i for b in blk if any(r in b for r in R_local) for i in b})
    P = [b for b in blk if not any(r in b for r in R_local)]

    total = {}
    nzsum = 0
    for m in range(1 << len(P)):
        U = [i for k in range(len(P)) if m >> k & 1 for i in P[k]]
        Sloc = sorted(A0 + U)
        loc = {g: k for k, g in enumerate(Sloc)}
        Rl = [loc[r] for r in R_local]
        out, nz = expansion_on(xs[Sloc], vs[Sloc], Rl, delta)
        nzsum += nz
        for Aset, w in out.items():
            gA = frozenset(Sloc[k] for k in Aset)
            total[gA] = total.get(gA, 0.0) + w

    Astar = exact_component(xs, vs, delta, R_local[0])
    return total, Astar, nzsum


def main():
    rng = np.random.default_rng(0)
    # 构造一族可控的三体构型：0 高速掠过 1（并在末端分离），2 远处旁观或参与
    cases = []
    for d02 in (6.0, 3.0):
        x = np.array([[-3.0, 0.30], [0.0, 0.0], [d02, 0.0]])
        v = np.array([[7.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        cases.append((f"掠过+旁观 d02={d02}", x, v))
    x = np.array([[-3.0, 0.30], [0.0, 0.0], [0.9, 0.0]])
    v = np.array([[7.0, 0.0], [0.0, 0.2], [0.0, 0.0]])
    cases.append(("掠过+近邻对", x, v))

    delta = 0.55
    ok_all = True
    print(f"{'case':>22} {'A*':>10} {'total@A*':>10} {'nz':>4} {'其余和':>9} {'判':>5}")
    print("-" * 66)
    for name, x, v in cases:
        total, Astar, nz = full_check([0, 1, 2], x, v, [0], delta)
        at = total.get(Astar, 0.0)
        rest = sum(w for A, w in total.items() if A != Astar)
        ok = (abs(at - 1.0) < 1e-9 and abs(rest) < 1e-9)
        ok_all &= ok
        print(f"{name:>22} {str(sorted(Astar)):>10} {at:>10.4f} {nz:>4d} {rest:>9.4f} "
              f"{'PASS' if ok else 'FAIL':>5}")
    print("\n" + ("PASS（含阳性对照）" if ok_all else "FAIL"))


if __name__ == "__main__":
    main()
