import numpy as np
rng = np.random.default_rng(0)
N = 200_000
# true enrichment levels: lognormal, median ~0.9 (matching the observed GFP signal distribution)
true_g = rng.lognormal(np.log(0.9), 1.2, N)
# true effect: present in only a fraction of peaks, magnitude 0.3 log2
eff = np.where(rng.random(N) < 0.3, rng.normal(0, 0.3, N), 0.0)
true_b = true_g * np.exp2(eff)
# observation = Poisson counts / depth (two independent replicates)
depth = 30.0   # expected counts per unit of signal
def obs(t):
    return rng.poisson(t * depth, N) / depth
g1, g2, b1, b2 = obs(true_g), obs(true_g), obs(true_b), obs(true_b)
gm, bm = (g1+g2)/2, (b1+b2)/2

print(f"{'pc':>7s} {'Var(y)':>9s} {'noise var':>9s} {'R2_max':>8s} "
      f"{'corr(y,true eff)':>15s}")
for pc in [1.0, 0.3, 0.1, 0.03, 0.01]:
    y  = np.log2((bm+pc)/(gm+pc))
    y1 = np.log2((b1+pc)/(g1+pc))
    y2 = np.log2((b2+pc)/(g2+pc))
    vy = np.var(y); nv = np.var(y1-y2)/4
    r  = np.corrcoef(y, eff)[0,1]
    print(f"{pc:7.2f} {vy:9.4f} {nv:9.4f} {1-nv/vy:8.3f} {r:15.3f}")
