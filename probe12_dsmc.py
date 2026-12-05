#!/usr/bin/env python3
"""
probe12_dsmc.py —— 边际空间的第一步：深度 0 基线（DSMC）

之前的引擎工作在**构型**空间，因此必须先有 MD 轨迹。范式真正的空间是**边际**：
代价是速度分辨率，不是粒子数。本脚本建立那个空间里的深度 0 基线。

深度 0 = 分子混沌 = Boltzmann 碰撞算符 = DSMC。
它和精确 MD 的差，就是账本（深度 >=1）要修的东西。

需要的东西：
  1. WCA 两体散射角 chi(b, g) —— 数值积分两体轨道
  2. DSMC 步：选对、按 g 接受、按 chi 散射

输出：同名初值下，DSMC 与 MD 的一体速度分布差，作为时间/碰撞数的函数。
"""

import numpy as np
from scipy.interpolate import RectBivariateSpline

RC = 2.0 ** (1.0 / 6.0)
RC2 = RC * RC


# ---------------------------------------------------------------- 两体散射
def wca_force2(d):
    """d = 相对位矢；返回 WCA 相对力（约化质量=1/2 的约定下，用相对加速度）。"""
    r2 = max(float(d @ d), 1e-12)
    coeff = 48.0 * r2 ** -7 - 24.0 * r2 ** -4
    return coeff * d


def Vpot(r):
    r2 = r * r
    if r2 >= RC2:
        return 0.0
    return 4.0 * (r2 ** -6 - r2 ** -3) + 1.0


def deflection(b, g, nu=800):
    """2D WCA 散射角。用 u = u_max*sin(t) 消掉 u_max 处的平方根奇点。"""
    if b >= RC or b <= 1e-12:
        return 0.0 if b >= RC else np.pi

    def root(u):
        return 1.0 - u * u - 4.0 * Vpot(b / u) / (g * g)

    if root(1.0) > 0:
        return 0.0
    lo, hi = 1e-9, 1.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if root(mid) > 0:
            lo = mid
        else:
            hi = mid
    umax = 0.5 * (lo + hi)
    t = np.linspace(0.0, np.pi / 2, nu)
    u = umax * np.sin(t)
    du = umax * np.cos(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = 1.0 - u ** 2 - 4.0 * np.array([Vpot(b / uu) if uu > 0 else 0.0 for uu in u]) / (g * g)
    val = np.maximum(val, 1e-16)
    f = du / np.sqrt(val)
    f[~np.isfinite(f)] = 0.0
    return float(np.pi - 2.0 * np.trapezoid(f, t))


def build_chi_table(nb=32, ng=16, gmin=0.4, gmax=3.2):
    bs = np.linspace(0.0, RC * 0.999, nb)
    gs = np.linspace(gmin, gmax, ng)
    tab = np.zeros((nb, ng))
    for i, b in enumerate(bs):
        for j, g in enumerate(gs):
            tab[i, j] = deflection(b, g)
    return bs, gs, tab


# ---------------------------------------------------------------- DSMC
def dsmc_step(vel, dt, rho, rng, bs, gs, tab, n_try=None):
    """一次 DSMC 步（空间均匀）。"""
    N = len(vel)
    if n_try is None:
        n_try = int(round(0.5 * N * rho * 2 * RC * 1.8 * dt)) + 1
    i = rng.integers(0, N, n_try)
    j = rng.integers(0, N, n_try)
    m = i != j
    i, j = i[m], j[m]
    gvec = vel[i] - vel[j]
    g = np.linalg.norm(gvec, axis=1)
    ok = g > 1e-9
    i, j, gvec, g = i[ok], j[ok], gvec[ok], g[ok]
    # 接受概率 ∝ g / g_max
    gmax = gs[-1]
    acc = rng.random(len(g)) < np.minimum(g / gmax, 1.0)
    i, j, gvec, g = i[acc], j[acc], gvec[acc], g[acc]
    if len(i) == 0:
        return 0
    # ★ 2D 的 dσ = db，故 b 在 [0, RC] 上均匀（不是 3D 的 b ∝ sqrt(u)）
    b = RC * rng.random(len(i))
    chi = tab[np.clip((b / RC * (len(bs) - 1) / 0.999).astype(int), 0, len(bs) - 1),
              np.clip(((g - gs[0]) / (gs[-1] - gs[0]) * (len(gs) - 1)).astype(int), 0, len(gs) - 1)]
    # 散射：相对速度绕质心转 chi（2D，随机方向）
    sign = rng.choice([-1.0, 1.0], size=len(i))
    ang = sign * chi
    ca, sa = np.cos(ang), np.sin(ang)
    gx = gvec[:, 0] * ca - gvec[:, 1] * sa
    gy = gvec[:, 0] * sa + gvec[:, 1] * ca
    gnew = np.stack([gx, gy], 1)
    vel[i] = vel[i] + 0.5 * (gnew - gvec)
    vel[j] = vel[j] - 0.5 * (gnew - gvec)
    return len(i)


def init_maxwell(N, T, rng, seed=0):
    r = np.random.default_rng(seed)
    v = r.normal(scale=np.sqrt(T), size=(N, 2))
    v -= v.mean(0)
    v *= np.sqrt(2 * T / (v * v).mean())
    return v


if __name__ == "__main__":
    import sys, time
    rng = np.random.default_rng(0)
    print("构建 WCA 散射表 ...", flush=True)
    t0 = time.time()
    bs, gs, tab = build_chi_table()
    print(f"  完成 {time.time()-t0:.1f}s")
    print(f"  chi(b=0, g=1.0) = {tab[0, np.argmin(abs(gs-1.0))]:.4f} rad (应有显著偏转)")
    print(f"  chi(b->RC, g)    = {tab[-1, len(gs)//2]:.4f} rad (应趋于 0)")
    np.savez("runs/chi_table.npz", bs=bs, gs=gs, tab=tab)

    # 用 Maxwell 分布做一次自洽性检查：DSMC 不动 Maxwell
    N, T = 4000, 1.0
    vel = init_maxwell(N, T, rng)
    v0 = vel.copy()
    rho = 0.15
    ncol = 0
    for k in range(2000):
        ncol += dsmc_step(vel, 0.002, rho, rng, bs, gs, tab)
    dT = abs((vel**2).mean() - (v0**2).mean()) / (v0**2).mean()
    print(f"\nMaxwell 自洽: <v^2> 相对变化 {dT:.2e}  (应为 ~0)  碰撞 {ncol}")
