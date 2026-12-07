#!/usr/bin/env python3
"""生成论文图片（6 张，英文标注，300 dpi）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans",
                     "axes.linewidth": 1.0, "figure.dpi": 110})


def fig1_schematic():
    """深度阶梯示意：零阶按势程长分。"""
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.axis("off")
    # 左：硬势阶梯
    ax.text(0.02, 0.75, "Hard / short-range", fontsize=12, fontweight="bold")
    ax.text(0.02, 0.55, "depth 0: binary collisions (DSMC)")
    ax.text(0.02, 0.40, "depth 1: + g(r_c)  (Enskog)")
    ax.text(0.02, 0.25, "depth 2: + ternary")
    # 右：软势阶梯
    ax.text(0.52, 0.75, "Soft / long-range", fontsize=12, fontweight="bold")
    ax.text(0.52, 0.55, "depth 0: Vlasov mean field")
    ax.text(0.52, 0.40, "depth 1: (binary χ empty)")
    ax.text(0.52, 0.25, "depth 2: + ternary")
    # 底部分劈
    ax.text(0.02, 0.06, "Potential splitting:  V = V_core(r<S) + V_tail(r>S)",
            fontsize=11, style="italic")
    plt.tight_layout()
    fig.savefig("figs/fig1_schematic.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig2_hard_depth1():
    """硬势深度1：碰撞率误差。"""
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    labels = ["depth 0\n(molecular chaos)", "depth 1\n(× g(r_c))"]
    vals = [26.8, 8.6]
    bars = ax.bar(labels, vals, width=0.55, color=["#d9534f", "#5cb85c"])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("collision-rate error (%)")
    ax.set_ylim(0, 32)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%",
                ha="center", fontsize=11, fontweight="bold")
    ax.set_title("Hard potential (WCA): depth-1 correction")
    plt.tight_layout()
    fig.savefig("figs/fig2_hard_depth1.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3_soft_depth2():
    """软势深度2：密度隆起演化。"""
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    solvers = ["MD", "Vlasov\n(depth 0)", "Vlasov+ternary\n(depth 2)"]
    vals = [-20.06, -2.19, -20.02]
    colors = ["black", "#d9534f", "#5cb85c"]
    ax.bar(solvers, vals, width=0.5, color=colors)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("centre-density change (%)")
    ax.set_ylim(-25, 0)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.4, f"{v:.2f}%", ha="center", fontsize=10)
    ax.set_title("Soft potential: depth-2 (ternary) matches MD")
    plt.tight_layout()
    fig.savefig("figs/fig3_soft_depth2.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig4_split():
    """劈分半径扫描：过冲穿过零。"""
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    r = [0.5, 0.6, 0.7, 0.8]
    d = [1.05, 0.04, -0.42, -2.88]
    ax.plot(r, d, "o-", color="#5cb85c", lw=1.5, ms=6)
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0.6, color="gray", ls="--", lw=0.8)
    ax.annotate("$r_c = S$", xy=(0.6, 0.04), xytext=(0.63, 0.9),
                fontsize=10, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlabel("split radius $r_c$")
    ax.set_ylabel("depth-2 $-$ MD (%)")
    ax.set_title("Optimal split at the potential width $S$")
    plt.tight_layout()
    fig.savefig("figs/fig4_split.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig5_cost():
    """成本缩放（log-log）。"""
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    N = np.array([1e5, 1e6, 1e7])
    t_gpu = np.array([5.7, 13.8, 29.4])  # CuPy
    ax.loglog(N, t_gpu, "o-", color="#5cb85c", lw=1.5, ms=6, label="Vlasov (GPU)")
    # MD 参考（O(N rho S^2)）
    t_md = np.array([197, 1933, 19330])  # 外推
    ax.loglog(N, t_md, "s--", color="#d9534f", lw=1.3, ms=5, label="MD (O(NρS²))")
    ax.set_xlabel("particle number $N$")
    ax.set_ylabel("time per step (ms)")
    ax.legend(frameon=False)
    ax.set_title("Sublinear GPU scaling")
    plt.tight_layout()
    fig.savefig("figs/fig5_cost.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig6_directions():
    """五个方向汇总。"""
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.axis("off")
    rows = [
        ("1. QSS", "non-thermal Fermi–Dirac (kurtosis 2.67)"),
        ("2. Electrolyte", "ion pairing g₊₋(0.15) = 1.37"),
        ("3. Self-assembly", "SALR cluster size ≈ 1.5–2 × repulsion range"),
        ("4. Dipolar fluid", "demagnetisation + chain formation"),
        ("5. Nucleation", "spinodal (no barrier for pure attraction)"),
    ]
    for i, (name, desc) in enumerate(rows):
        y = 0.85 - i * 0.18
        ax.text(0.02, y, name, fontsize=11, fontweight="bold")
        ax.text(0.28, y, desc, fontsize=11)
    ax.set_title("Five long-range problems, computed at N = 10⁴–10⁵",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig("figs/fig6_directions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import os
    os.makedirs("figs", exist_ok=True)
    fig1_schematic()
    fig2_hard_depth1()
    fig3_soft_depth2()
    fig4_split()
    fig5_cost()
    fig6_directions()
    print("figures saved to figs/")
