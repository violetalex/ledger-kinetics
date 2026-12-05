#!/usr/bin/env python3
"""
probe11_centering_operator.py —— 中心化算符 M / 反向算符 I 的实现与检验

原文 `03-centering.tex:64-82`（cor cent:pattern-collapse）：

    E_R      = sum_{D⊂R} (-1)^{|D|} iota^R_D f_D F~_{R\\D}      (cent:collapsed-centering, :73-76)  ← 带符号
    F~_R     = sum_{D⊂R}          iota^R_D f_D E_{R\\D}          (cent:collapsed-inverse,   :78-81)  ← 无符号

其中 `:66-69`
    iota^R_D(Z_R) = prod_{i∈D} prod_{j∈R\\{i}} 1{|x_i - x_j| > eps}
    => iota^R_D = 1  <=>  D ⊆ iso(R),  iso(R) = { i∈R : 与 R 中其余全部 > eps }

层算符（`:421-427`）：  A_hat_j = M_{t_j} C_j^{phys,<K_j} I_{t_{j-1}}   —— 顶上带符号、底下不带

本脚本：把 M、I 实现成「按子集索引的族」上的线性算符，检验

    ★  I ∘ M = id          （正判据）
    ★  M ∘ I ≠ id          （阳性对照：若放反符号，这条就不会成立）

若两条同时成立，才说明符号结构实现正确。
"""

import itertools
import json

import numpy as np

EPS = 1.122462048309373     # WCA 程长


def iso_of(R, x, eps=EPS):
    """R 中与其余全部标签都 > eps 的标签集合。"""
    out = set()
    for i in R:
        if all(np.hypot(*(x[i] - x[j])) > eps for j in R if j != i):
            out.add(i)
    return out


def iota(R, D, x, eps=EPS):
    """iota^R_D ∈ {0,1}：D 中每个标签都与 R\\{i} 全部 > eps。"""
    return 1.0 if D <= iso_of(R, x, eps) else 0.0


def build_ops(R, x, f, eps=EPS):
    """在 R 的全部子集上构造 M、I 两个矩阵（行=E 或 F~ 的索引，列=输入的索引）。"""
    subs = [frozenset(s) for r in range(len(R) + 1)
            for s in itertools.combinations(sorted(R), r)]
    idx = {s: k for k, s in enumerate(subs)}
    n = len(subs)
    M = np.zeros((n, n))
    I = np.zeros((n, n))
    for Rset in subs:
        for D in subs:
            if not D <= Rset:
                continue
            io = iota(Rset, D, x, eps)
            if io == 0.0:
                continue
            Rest = Rset - D
            coef = io * f(D)
            M[idx[Rset], idx[Rest]] += coef * ((-1.0) ** len(D))   # 带符号
            I[idx[Rset], idx[Rest]] += coef                        # 无符号
    return M, I, idx, subs


def main():
    rng = np.random.default_rng(5)
    nlab = 4
    R = list(range(nlab))

    def f(D):
        # 测试用：给每个子集一个正因子（乘积型，和原文 f_D 的角色一致）
        return float(np.prod([1.0 + 0.3 * (i + 1) for i in D])) if D else 1.0

    rows = []
    ok_im = ok_mi_control = 0
    trials = 0
    for t in range(200):
        # 随机构型：让部分标签彼此靠得很近，制造非平凡的 iso 结构
        x = rng.random((nlab, 2)) * (2.5 * EPS)
        if t % 3 == 0:
            x[1] = x[0] + rng.normal(scale=0.3 * EPS, size=2)   # 造一对贴近的
        M, I, idx, subs = build_ops(R, x, f)
        P_IM = I @ M
        P_MI = M @ I
        e_id = np.abs(P_IM - np.eye(len(subs))).max()
        d_id = np.abs(P_MI - np.eye(len(subs))).max()
        trials += 1
        if e_id < 1e-9:
            ok_im += 1
        if d_id > 1e-9:
            ok_mi_control += 1
        rows.append((t, e_id, d_id, len(iso_of(R, x))))

    print(f"试验 {trials} 个构型（4 标签，随机位置 + 1/3 构造贴近对）")
    print(f"  I∘M = id 成立: {ok_im}/{trials}   最大偏差 "
          f"{max(r[1] for r in rows):.2e}")
    print(f"  阳性对照 M∘I ≠ id: {ok_mi_control}/{trials}   最大偏差 "
          f"{max(r[2] for r in rows):.2e}")
    iso_hist = {}
    for r in rows:
        iso_hist[r[3]] = iso_hist.get(r[3], 0) + 1
    print(f"  iso(R) 大小分布 {dict(sorted(iso_hist.items()))}  "
          f"(若全为 4，则 M=I 且检验无信息)")
    verdict = (ok_im == trials and ok_mi_control > trials * 0.5 and max(iso_hist) < nlab)
    print("\n  " + ("PASS（符号结构正确，且检验有判别力）" if verdict
                    else "FAIL 或无信息"))
    json.dump(rows, open("runs/probe11_centering.json", "w"))


if __name__ == "__main__":
    main()
