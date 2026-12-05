#!/usr/bin/env python3
"""
driver02_seeds.py (v3)

按 **rho*t** 对齐（保留 Enskog 速度修正；按实测碰撞数对齐会把它吸收掉）。
把密度推到 eta>0.2，看修正是否终于显形。

报 A(rho*t; rho) 的 mean +- SEM，以及相对最低密度的 dA。
"""

import json
import sys

import numpy as np

import probe02_eta_scaling as P

TAUS = [0.2, 0.4, 0.6, 0.8]      # 单位 rho*t
COL = 0                          # 0 = rho*t ; 1 = 实测碰撞数


def interp(series, taus):
    arr = np.array(series)
    t = arr[:, COL]
    out = []
    for ts in taus:
        if ts > t[-1] or len(t) < 2:
            out.append((np.nan, np.nan))
        else:
            out.append((float(np.interp(ts, t, arr[:, 2])),
                        float(np.interp(ts, t, arr[:, 3]))))
    return out


def main():
    dens = [float(x) for x in sys.argv[1:]] or [0.02, 0.16, 0.32, 0.50]
    S = 6
    res = []

    for rho in dens:
        A_at = [[] for _ in TAUS]
        nus = []
        for s in range(S):
            r = P.run(rho, seed=s)
            nus.append(r["nu_over_rho"])
            for k, (a, _) in enumerate(interp(r["series"], TAUS)):
                A_at[k].append(a)
        row = dict(rho=rho, eta=rho * np.pi / 4, n_seeds=S,
                   nu_over_rho=float(np.mean(nus)),
                   dE_max=float(r["energy_drift"]))
        for k, ts in enumerate(TAUS):
            a = np.array(A_at[k], dtype=float)
            a = a[~np.isnan(a)]
            row[f"A_{ts}"] = float(a.mean())
            row[f"A_{ts}_sem"] = float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else float("nan")
        res.append(row)
        print(f"eta={row['eta']:.3f} rho={rho:.3f} nu/rho={row['nu_over_rho']:.3f} dE={row['dE_max']:.1e}  "
              + " ".join(f"A({ts})={row[f'A_{ts}']:.4f}+-{row[f'A_{ts}_sem']:.4f}" for ts in TAUS),
              flush=True)

    print("\n=== A(rho*t; rho) ===")
    print(f"{'t':>5}" + "".join(f"{r['eta']:>20.3f}" for r in res))
    print("-" * (5 + 20 * len(res)))
    for ts in TAUS:
        line = f"{ts:>5.1f}"
        for r in res:
            line += f"{r[f'A_{ts}']:>11.5f}+-{r[f'A_{ts}_sem']:<8.5f}"
        print(line)

    print("\n=== dA = A(eta) - A(eta_min)，及 dA/eta ===")
    base = res[0]
    for ts in TAUS:
        print(f"  t={ts}  (A_base={base[f'A_{ts}']:.5f})")
        for r in res[1:]:
            d = r[f"A_{ts}"] - base[f"A_{ts}"]
            sem = np.hypot(r[f"A_{ts}_sem"], base[f"A_{ts}_sem"])
            print(f"    eta={r['eta']:.3f}  dA={d:>+.5f}+-{sem:.5f} ({abs(d)/sem:>4.1f} sig)  "
                  f"dA/eta={d/r['eta']:>+.4f}  dA/eta^2={d/r['eta']**2:>+.4f}")

    json.dump(res, open("runs/probe02_seeds_rhoT.json", "w"), indent=2)
    print("\n-> runs/probe02_seeds_rhoT.json")


if __name__ == "__main__":
    main()
