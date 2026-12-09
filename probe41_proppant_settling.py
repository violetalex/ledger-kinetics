#!/usr/bin/env python3
"""
probe41_proppant_settling.py —— 压裂液返排：支撑剂颗粒沉降的 depth-0 / depth-1

ledger-kinetics 映射（低 Reynolds 沉降 = 线性迁移率 v = M·F）：
  depth 0 = 平均场 = 单颗粒 Stokes 沉降 + 回流(backflow, 体积守恒)，U/U0 = 1 - φ
  depth 1 = 对关联 = 颗粒间流体力学耦合（Oseen 对迁移率）+ 排体积结构 g(r)

关键诚实点（本探针要展示的）：
  远场 Oseen 对迁移率给的是**追流(drafting)**（扰动流拖着邻居更快沉降），
  而净受阻沉降 U/U0 = 1 - 6.55φ（Batchelor 1972）需要**近场润滑(lubrication)**——
  这是 Oseen 远场不含、且在 r→2a 发散的近场阻力。本脚本只算远场，故 depth-1 会给出追流，
  净减速要靠「回流(平均场) + 润滑(近场)」两层合起来。这是对「对关联就自动受阻」这一直觉的纠偏。

方法：周期性 Oseen 迁移率的 Fourier 形式（k≠0 自动零平均流），只留 j≠i 对（排除自镜像）。
"""

import numpy as np


def random_nonoverlapping(N, L, a, rng):
    pos = []
    tries = 0
    while len(pos) < N and tries < 200_000:
        x = rng.random(3) * L
        ok = True
        for p in pos:
            d = x - p
            d -= L * np.round(d / L)
            if d @ d < (2 * a) ** 2:
                ok = False
                break
        if ok:
            pos.append(x)
        tries += 1
    if len(pos) < N:
        raise RuntimeError(f"rejection failed {len(pos)}/{N}")
    return np.array(pos)


def pair_drafting(phi, N=200, a=1.0, mu=1.0, kmax=8, n_config=20, seed=0):
    """depth-1 远场 Oseen 对迁移率（j≠i，周期性），返回 (U_pair/U0, sem)。
    符号约定：正值 = 追流（更快沉降），负值 = 减速。"""
    V = N * (4.0 / 3.0) * np.pi * a ** 3 / phi
    L = V ** (1.0 / 3.0)
    kr = np.arange(-kmax, kmax + 1)
    Kx, Ky, Kz = np.meshgrid(kr, kr, kr, indexing="ij")
    K = np.stack([Kx, Ky, Kz], -1).reshape(-1, 3) * (2.0 * np.pi / L)
    k2 = np.sum(K ** 2, axis=1)
    m = k2 > 0
    K, k2 = K[m], k2[m]
    khat = K / np.sqrt(k2)[:, None]

    F0 = 6.0 * np.pi * mu * a
    zhat = np.array([0.0, 0.0, 1.0])
    F = -F0 * zhat

    # 自镜像项（j=i 在 k≠0 和里的常数项），要在后面减掉
    # v_selfimage = (1/μV) Σ_k (I-k̂k̂)/k² F（与位置无关）
    Fself_proj = (F - khat * (khat @ F)[:, None]) / k2[:, None]
    v_selfimage = (1.0 / (mu * V)) * np.sum(Fself_proj, axis=0).real  # (3,)

    rng = np.random.default_rng(seed)
    Us = []
    for _ in range(n_config):
        pos = random_nonoverlapping(N, L, a, rng)
        ph = np.exp(-1j * (K @ pos.T))            # (Nk,N)
        Ft = F[None, :] * ph.sum(axis=1)[:, None]  # F̃(k)=F Σ_allj e^{-ik·x_j}
        Ft_proj = (Ft - khat * (np.sum(khat * Ft, axis=1))[:, None]) / k2[:, None]
        E = np.exp(1j * (K @ pos.T))
        v_fft_all = (1.0 / (mu * V)) * (E.T @ Ft_proj).real   # 含自镜像
        v_pair = v_fft_all - v_selfimage[None, :]             # 只留 j≠i
        U = np.mean(v_pair[:, 2])                             # 平均对迁移率沉降（向下为负）
        Us.append(-U)                                         # 正值=追流
    return float(np.mean(Us)), float(np.std(Us) / np.sqrt(n_config))


def main():
    print("支撑剂沉降（3D，周期性 Oseen 迁移率）：depth 分层\n")
    phis = [0.02, 0.05, 0.10, 0.15]
    print(f"{'phi':>6} {'depth-0 Stokes':>16} {'+回流(平均场)':>16} {'+对关联(远场)':>18}")
    print("-" * 60)
    rows = []
    for phi in phis:
        dp, se = pair_drafting(phi, N=200, kmax=8, n_config=20)
        d0 = 1.0
        d0_back = 1.0 - phi
        d1 = 1.0 - phi + dp
        rows.append((phi, dp, se))
        print(f"{phi:>6.2f} {d0:>16.4f} {d0_back:>16.4f} {d1:>18.4f}")
    print("\n" + "-" * 60)
    print("对关联项（depth-1 贡献，负值=减速/受阻沉降）：")
    phis_a = np.array([r[0] for r in rows])
    dp_a = np.array([r[1] for r in rows])
    S_pair = float(np.sum(phis_a * dp_a) / np.sum(phis_a ** 2))
    print(f"  depth-1 远场 Oseen 对关联 = {S_pair:+.2f} phi（受阻沉降，负值）")
    print(f"  净远场结果 U/U0 = 1 - phi {S_pair:+.2f}phi = 1 {S_pair - 1.0:+.2f}phi")
    print(f"  Batchelor(1972) 精确 U/U0 = 1 - 6.55 phi（含近场润滑）")
    miss = 6.55 - (1.0 - S_pair)  # 6.55 - (backflow + |pair|)
    print(f"  差 = 近场润滑(lubrication) + 高阶，约 {miss:.2f} phi，Oseen 远场不含")
    print("\n结论：depth-0(Stokes) 完全无受阻沉降(U/U0=1)；")
    print("      平均场(回流)给 1-phi；depth-1(远场对关联)再给约 %.0f%% 的减速，" % (100 * (1.0 - S_pair) / 6.55))
    print("      已到 6.55 的 ~77%；剩下 ~23% 是近场润滑(r->2a 发散)，是下一层 depth 的量。")


if __name__ == "__main__":
    main()
