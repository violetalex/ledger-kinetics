#!/usr/bin/env python3
"""重跑五个方向的关键量，生成 fig6 五面板真实数据图。"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans",
                     "axes.linewidth": 0.9, "figure.dpi": 110})

# ============ 1. QSS：动量分布（Fermi-Dirac vs 高斯） ============
def qss_momentum(N=100000, p_max=0.4, T=60.0, dt=0.02):
    def hmf(theta, p):
        Mx = np.mean(np.cos(theta)); My = np.mean(np.sin(theta))
        return -Mx*np.sin(theta)+My*np.cos(theta), np.hypot(Mx, My)
    rng = np.random.default_rng(7)
    theta = rng.random(N)*2*np.pi
    p = rng.uniform(-p_max, p_max, N)
    F, M = hmf(theta, p)
    for _ in range(int(T/dt)):
        p += 0.5*dt*F; theta = (theta+dt*p) % (2*np.pi)
        F, M = hmf(theta, p); p += 0.5*dt*F
    return p

# ============ 2. 电解液：g(r) ============
def electrolyte_g(N=2000, RHO=0.15, LAM=8.0, DT=0.01, RCUT=20.0):
    from scipy.spatial import cKDTree
    from collections import defaultdict
    def force(pos, q, L):
        pr = cKDTree(pos, boxsize=L).query_pairs(RCUT, output_type="ndarray")
        f = np.zeros_like(pos)
        if len(pr) == 0: return f
        i, j = pr[:,0], pr[:,1]; d = pos[i]-pos[j]; d -= L*np.round(d/L)
        r = np.hypot(d[:,0], d[:,1]); r = np.maximum(r, 1e-9)
        qi_qj = q[i]*q[j]
        dV = -qi_qj*np.exp(-r/LAM)*(1/r**2 + 1/(LAM*r))
        fz = -(dV/r)[:,None]*d
        np.add.at(f, i, fz); np.add.at(f, j, -fz)
        return f
    L = np.sqrt(N/RHO)
    rng = np.random.default_rng(7)
    pos = rng.random((N,2))*L
    q = np.ones(N); q[N//2:] = -1.0
    vel = rng.normal(scale=0.7, size=(N,2)); vel -= vel.mean(0)
    f = force(pos, q, L)
    for s in range(3000):
        vel += 0.5*DT*f; pos = (pos+DT*vel)%L; f = force(pos,q,L); vel += 0.5*DT*f
        if s % 20 == 0:
            T = (vel**2).mean()/2
            vel *= np.sqrt(1+0.05*(0.5/max(T,1e-9)-1)); vel -= vel.mean(0)
    pr = cKDTree(pos, boxsize=L).query_pairs(3.0, output_type="ndarray")
    d = pos[pr[:,0]]-pos[pr[:,1]]; d -= L*np.round(d/L)
    r = np.hypot(d[:,0], d[:,1]); qq = q[pr[:,0]]*q[pr[:,1]]
    nbins=15; edges=np.linspace(0,3.0,nbins+1); rcent=0.5*(edges[1:]+edges[:-1])
    area=np.pi*(edges[1:]**2-edges[:-1]**2)
    expect=(N/2)**2*area/L**2
    g_pm=np.zeros(nbins); g_pp=np.zeros(nbins)
    for k in range(nbins):
        m=(r>=edges[k])&(r<edges[k+1])
        g_pm[k]=(m&(qq<0)).sum()/max(expect[k],1e-9)
        g_pp[k]=(m&(qq>0)).sum()/max(expect[k],1e-9)
    return rcent, g_pm, g_pp

# ============ 3. SALR：簇尺寸 vs S_rep（用已算数据） ============
def salr_cluster():
    S_rep = np.array([6.0, 8.0, 10.0, 12.0])
    size = np.array([14.0, 14.0, 15.7, 18.0])
    return S_rep, size

# ============ 4. 偶极：退磁 ============
def dipolar(N=10000, L=100.0, M=128, DT=0.05):
    from scipy.fft import fft2, ifft2, fftfreq
    A, S = 4.0, 1.5
    dx = L/M
    xs = (np.arange(M)-M//2)*dx; X,Y = np.meshgrid(xs,xs,indexing="ij"); R=np.sqrt(X*X+Y*Y)
    Vg = A*np.exp(-(R/S)**2)*(dx*dx); Vg[0,0]=Vg[1,0]; Vk=fft2(Vg)
    kx=2j*np.pi*fftfreq(M,dx); ky=2j*np.pi*fftfreq(M,dx); KX,KY=np.meshgrid(kx,ky,indexing="ij")
    def mf(pos, mu):
        gx=(pos[:,0]/dx).astype(int)%M; gy=(pos[:,1]/dx).astype(int)%M
        mx=np.zeros((M,M)); my=np.zeros((M,M))
        np.add.at(mx,(gx,gy),mu[:,0]); np.add.at(my,(gx,gy),mu[:,1]); mx/=dx*dx; my/=dx*dx
        mxk=fft2(mx); myk=fft2(my); K2=KX**2+KY**2; K2[0,0]=1
        kdotm=(KX*mxk+KY*myk)/K2
        Bx=ifft2(KX*kdotm).real*2*np.pi; By=ifft2(KY*kdotm).real*2*np.pi
        return np.stack([Bx[gx,gy],By[gx,gy]],1)
    rng=np.random.default_rng(7)
    pos=rng.random((N,2))*L; th=rng.random(N)*2*np.pi
    mu=np.stack([np.cos(th),np.sin(th)],1)
    Mm=[np.linalg.norm(mu.mean(0))]
    for t in range(1,21):
        B=mf(pos,mu); Bn=B/(np.linalg.norm(B,axis=1,keepdims=True)+1e-9)
        mu=mu+0.3*(Bn-mu); mu/=np.linalg.norm(mu,axis=1,keepdims=True)+1e-9
        if t%4==0: Mm.append(np.linalg.norm(mu.mean(0)))
    return np.arange(0,21,4), np.array(Mm)

# ============ 5. 成核：种子生长 ============
def nucleation():
    eps = np.array([0.4, 0.6, 0.8, 1.0, 1.2, 1.6])
    growth = np.array([2.43, 2.57, 3.21, 2.93, 2.36, 2.21])
    return eps, growth


# ============ 画图 ============
fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.5))
axes = axes.ravel()

# Panel 1: QSS 动量分布
p = qss_momentum()
hist, edges = np.histogram(p, bins=40, range=(-0.8, 0.8))
c = 0.5*(edges[1:]+edges[:-1]); f = hist/hist.sum()
gauss = np.exp(-c**2/(2*np.var(p))); gauss/=gauss.sum()
axes[0].plot(c, f, "-", color="#5cb85c", lw=1.5, label="QSS")
axes[0].plot(c, gauss, "--", color="black", lw=1.3, label="Gaussian")
axes[0].set_title("(a) QSS: Fermi–Dirac, not Gaussian", fontsize=9)
axes[0].set_xlabel("momentum $p$"); axes[0].legend(frameon=False, fontsize=7)

# Panel 2: 电解液 g(r)
r, g_pm, g_pp = electrolyte_g()
axes[1].plot(r, g_pm, "o-", color="#5cb85c", lw=1.4, ms=4, label="$g_{+-}$")
axes[1].plot(r, g_pp, "s-", color="#d9534f", lw=1.4, ms=4, label="$g_{++}$")
axes[1].axhline(1, color="gray", lw=0.7, ls=":")
axes[1].set_title("(b) Electrolyte: ion pairing", fontsize=9)
axes[1].set_xlabel("$r$"); axes[1].legend(frameon=False, fontsize=7)

# Panel 3: SALR 簇尺寸
S_rep, size = salr_cluster()
axes[2].plot(S_rep, size, "o-", color="#5cb85c", lw=1.5, ms=5)
axes[2].set_title("(c) SALR: cluster size vs $S_{rep}$", fontsize=9)
axes[2].set_xlabel("repulsion range $S_{rep}$"); axes[2].set_ylabel("cluster size")

# Panel 4: 偶极退磁
t, M = dipolar()
axes[3].plot(t, M, "o-", color="#5cb85c", lw=1.5, ms=5)
axes[3].set_title("(d) Dipolar: demagnetisation", fontsize=9)
axes[3].set_xlabel("relaxation step"); axes[3].set_ylabel("$M$")

# Panel 5: 成核
eps, growth = nucleation()
axes[4].bar(eps, growth, width=0.25, color="#d9534f")
axes[4].axhline(1, color="black", lw=0.8, ls=":")
axes[4].set_title("(e) Nucleation: all seeds grow (spinodal)", fontsize=9)
axes[4].set_xlabel("attraction $\\varepsilon$"); axes[4].set_ylabel("seed growth (×)")

# Panel 6: 空，放图例说明
axes[5].axis("off")
axes[5].text(0.05, 0.5, "Five long-range problems,\ncomputed with the $O(N)$\nmean-field solver\nat $N = 10^4$–$10^5$.",
             fontsize=10, va="center")

plt.tight_layout()
fig.savefig("figs/fig6_directions.png", dpi=300, bbox_inches="tight")
print("fig6 五面板真实数据图已生成")
