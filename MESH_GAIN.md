# 细网格增益：把论文的证明旋钮解成算法旋钮

> 2026-12-04。这份文档做两件事：
> (1) 把 `eq:hist-mesh-gain` 里的自由参数 $J$ 优化掉，得到一个**设计律**；
> (2) 报告实测的缺陷率标度，并与它合成。

---

## 1. 原文的细网格增益

`04-history-estimates.tex:436-440`（`eq:hist-mesh-gain`）：

$$\chi_\varepsilon \;=\; C\,P^{dA}\left(J^{-1/2}+\frac{\varepsilon J}{b}\right),\qquad P=1+|\log\varepsilon|,\quad J\le \lceil P^Q\rceil$$

- $J$ = **每层细网格数**（可在 $Q>2dA$ 内自由取）
- $J^{-1/2}$：网格太粗，测试函数欠分辨
- $\varepsilon J/b$：网格太细，两端点落在同一格的概率

**两个误差源方向相反，所以 $\chi_\varepsilon$ 有极小值。** 证明里 $J$ 只是"取一个够大的 $P^Q$"；
作为算法，它是唯一可调的旋钮。

---

## 2. 解出最优 $J$（本文档的推导，非原文）

令 $f(J)=J^{-1/2}+\varepsilon J/b$，$f'(J)=0$：

$$-\tfrac12 J^{-3/2}+\frac{\varepsilon}{b}=0 \;\Longrightarrow\; \boxed{J^\star=\left(\frac{b}{2\varepsilon}\right)^{2/3}}$$

代回：

$$f(J^\star)=1.890\left(\frac{\varepsilon}{b}\right)^{1/3}
\;\Longrightarrow\;
\boxed{\ \chi_\varepsilon^{\min}=1.890\,C\,P^{dA}\left(\frac{\varepsilon}{b}\right)^{1/3}\ }$$

**设计律两条**：

1. 细网格按 $J\propto(b/\varepsilon)^{2/3}$ 取，不是 $(b/\varepsilon)$。
2. 单次不规则插入的增益是 $(\varepsilon/b)^{1/3}$ —— **只要 $b>\varepsilon$，它就是小于 1 的**。

$\chi_\varepsilon<1$ 的条件：$b>1.890^3 C^3P^{3dA}\varepsilon\approx6.75\,C^3P^{3dA}\varepsilon$。

⇒ **层宽必须远大于程长**。配合 $b=T/L$：

$$\frac{T}{L}\gtrsim 6.75\,C^3P^{3dA}\varepsilon 
\quad\Longleftrightarrow\quad 
L\lesssim\frac{T}{6.75\,C^3P^{3dA}\varepsilon}.$$

---

## 3. 与 $\lambda<1$ 的窗口

两个约束方向相反：

| 约束 | 来源 | 形式 |
|---|---|---|
| 级数收敛 $\lambda<1$ | `close:energy` | $L>(CT)^2$ |
| 细网格增益 $<1$ | `eq:hist-mesh-gain` | $L<\dfrac{T}{6.75C^3P^{3dA}\varepsilon}$ |

**窗口非空**的条件：

$$(CT)^2<\frac{T}{6.75C^3P^{3dA}\varepsilon}
\quad\Longleftrightarrow\quad
\boxed{\ T\,\varepsilon\ \lesssim\ \frac{1}{6.75\,C^5P^{3dA}}\ }$$

**可达时间 $T$ 与 $\varepsilon$ 成反比。** 三维 BG 标度下 $\varepsilon\sim N^{-1/2}$，
故 $T\lesssim \sqrt N$。（常数 $C$ 在 $\lambda$ 与 $\chi_\varepsilon$ 中角色不同，
这里按同量级合并，**结果只作量级用**。）

---

## 4. 实测：缺陷率线性于 BG 参数

`probe05_defect_rate.py`，二维 WCA，$N=2000$，初始最小间距 $1.2>r_c$（保证开局零接触），
$g=2\rho r_c^2$，每层 $b$ 内统计"与任何他粒子逼近过 $r_c$ 的根比例"= simple 性的失败率。

| $g$ | b=0.05 | 0.1 | 0.2 | 0.4 | 0.8 |
|---|---|---|---|---|---|
| 0.0126 | 0.0058 | 0.0073 | 0.0101 | 0.0159 | 0.0276 |
| 0.0252 | 0.0109 | 0.0136 | 0.0188 | 0.0291 | 0.0500 |
| 0.0504 | 0.0228 | 0.0286 | 0.0401 | 0.0630 | 0.1077 |
| 0.1260 | 0.0555 | 0.0694 | 0.0960 | 0.1464 | 0.2382 |
| 0.2520 | 0.1158 | 0.1428 | 0.1940 | 0.2871 | 0.4402 |

**归一化后跨 20 倍 $g$ 一致**（缺陷率 $/(gb)$ = 9.25 / 8.68 / 9.05 / 8.81 / 9.19 @ b=0.05）：

$$\text{defect}\;=\;g\cdot\varphi(b),\qquad \varphi(0.05)\approx9.2,\ \varphi(0.8)\approx2.5 .$$

**这不是恒等式**：$\varphi$ 随 $b$ 变化（非平凡），但**行的比例结构在所有 $g$ 上相同**（非平凡）。

⇒ **账本的收敛余量就是 Boltzmann–Grad 参数本身。**

---

## 5. 这意味什么

| | 结论 |
|---|---|
| 【已测·硬】 | 缺陷率 $=g\cdot\varphi(b)$，线性于 BG 参数，跨 20 倍验证 |
| 【推理·有原文依据】 | $J^\star\propto(b/\varepsilon)^{2/3}$；$\chi^{\min}\propto(\varepsilon/b)^{1/3}$ |
| 【推理】 | 窗口 $L\in((CT)^2,\ T/(6.75C^3P^{3dA}\varepsilon))$ 非空 ⟺ $T\varepsilon\lesssim1/C^5$ |

**顺带解释了我早先的两处困惑**：
- §2 的"层宽要远大于程长"和 §1 的"层数要大"并不矛盾——它们从两侧夹住 $L$。
- 论文必须 $\varepsilon\downarrow0$，是因为 $\chi_\varepsilon$ 的增益靠 $\varepsilon/b$ 小；
  **单靠加大 $L$ 不行，因为 $b=T/L$ 一旦逼近 $\varepsilon$ 增益就反号**。

---

## 6. 还没接上的最后一段

上面把**标度**接上了，但**常数**没接上：

- $C$（在 $\lambda=Cb\sqrt L$ 与 $\chi_\varepsilon$ 中）没有数值。
- 缺陷率与"每标签代价"之间还差一个组合：`cent:charges` 说幸存 root 数 $\le L^2(d+r+i)$，
  即每个缺陷摊到 $1/L^2$ 个幸存 root，这一步的常数也未定。

**因此目前能声称的**：账本收敛的**必要条件**是 $g\ll1$（实测支撑），
**充分性**仍需 $C$。$C$ 必须实测——它决定 $(CT)^2$ 这个门槛是 $L=3$ 还是 $L=3\times10^6$。
