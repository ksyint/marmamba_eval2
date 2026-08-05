"""Recompute every number quoted in README Appendix B.

The review in Appendix B makes claims about the UNISFM manuscript's internal
consistency -- that its equal-category means reproduce, that its MAR PSNR and
RMSE columns appear to be aggregated differently, that the double affine
projection in its sparse endpoint is redundant, that its Eq. (4) is correct
despite looking like it has the wrong regulariser. A review that asserts such
things without showing the arithmetic is worth very little, so this script
derives all of them from the manuscript's own published tables.

    python tools/review/check_paper_arithmetic.py

Sections [1]-[6] use only numbers transcribed from the paper. Sections [7]-[9]
are small numerical experiments on synthetic operators of the same shape,
checking algebraic claims that hold for any A, J_R and P_T.

Nothing here touches the dataset, the checkpoints or the model code; it needs
only numpy.
"""

import numpy as np

print("=" * 74)
print("PAPER CONSISTENCY CHECKS")
print("=" * 74)

cat = ["Large", "Medium", "Small", "Tiny"]
nmask = np.array([3, 2, 3, 2])          # Large{1,7,6} Med{2,0} Small{9,8,4} Tiny{3,5}
mm = np.array([47.059, 47.559, 50.763, 51.988])
notail = np.array([47.450, 49.699, 53.981, 54.579])
uni = np.array([48.584, 49.975, 54.111, 54.938])

print("\n[1] Table VIII equal-category means")
for name, v, paper in (("MARMamba", mm, 49.342),
                       ("UniSFM w/o tail", notail, 51.427),
                       ("UniSFM", uni, 51.902)):
    print(f"    {name:18s} recomputed {v.mean():.4f}   paper {paper}")

w = nmask / nmask.sum()
eq = uni.mean() - mm.mean()
cw = (uni * w).sum() - (mm * w).sum()
print("\n[2] Does category balancing actually change the headline?")
print(f"    equal-category margin  {eq:.4f} dB   (paper 2.5599)")
print(f"    case-weighted margin   {cw:.4f} dB")
print(f"    difference             {abs(eq - cw):.4f} dB")

d = uni - notail
print("\n[3] Tail-adaptation gain")
for c, x in zip(cat, d):
    print(f"    {c:7s} +{x:.3f}")
print(f"    equal-mean {d.mean():.4f} (paper 0.4746) | Large {d[0]:.4f} (paper 1.1339)")

print("\n[4] Is the reported dPSNR consistent with the reported RMSE ratio?")
rows = [("Sparse", 0.0122182, 0.0115169, 0.4984),
        ("Low dose", 0.0056719, 0.0056614, 0.0146),
        ("MAR", 1.071930, 0.823602, 2.5599)]
for name, r_base, r_ours, dpsnr in rows:
    implied = 20 * np.log10(r_base / r_ours)
    print(f"    {name:9s} implied {implied:7.4f} | reported {dpsnr:7.4f} | gap {implied - dpsnr:+.4f} dB")

print("\n[5] SSIM saturation: absolute vs relative")
pairs = [("MAR", 0.99490, 0.99669), ("Sparse", 0.951771, 0.953391),
         ("Low dose", 0.976367, 0.976854)]
for name, a, b in pairs:
    rel = 100 * (1 - (1 - b) / (1 - a))
    print(f"    {name:9s} +{b - a:.6f} absolute  =  {rel:5.1f}% reduction in (1-SSIM)")

print("\n[6] Eq.(2) gate profile  w_MAR = w_nonsparse * H(m/0.01),  H(t)=t^2(3-2t)")
for m in (0.0, 0.001, 0.0025, 0.005, 0.0075, 0.01, 0.02):
    t = min(1.0, max(0.0, m / 0.01))
    print(f"    m={m:6.4f}  H={t * t * (3 - 2 * t):.4f}")
print(f"    H'(0) = 0 exactly;  H''(0) = 6/0.01^2 = {6 / 0.01 ** 2:.0f}")

print("\n[7] Is the double affine projection in the sparse endpoint redundant?")
rng = np.random.default_rng(0)
A = rng.standard_normal((6, 20))
y = rng.standard_normal(6)
Ap = np.linalg.pinv(A)


def P(u):
    return u - Ap @ (A @ u - y)


xb, v = rng.standard_normal(20), rng.standard_normal(20)
print(f"    ||P(P(xb)+v) - P(xb+v)||   = {np.linalg.norm(P(P(xb) + v) - P(xb + v)):.3e}")
print(f"    ||P(P(xb)+v) - (P(xb)+(I-A^+A)v)|| = "
      f"{np.linalg.norm(P(P(xb) + v) - (P(xb) + (np.eye(20) - Ap @ A) @ v)):.3e}")

print("\n[8] Eq.(4): does the lambda*I form really equal the lambda*P_T form?")
n = 30
JR = rng.standard_normal((n, n))
PT = np.diag((rng.random(n) > 0.4).astype(float))   # projector onto editable rays
B = JR @ PT
r = rng.standard_normal(n)
lam = 0.3
z_I = np.linalg.solve(B.T @ B + lam * np.eye(n), B.T @ r)
print(f"    ||z - P_T z||  = {np.linalg.norm(z_I - PT @ z_I):.3e}   (0 => z already lies in range(P_T))")


def obj(ds):
    return np.linalg.norm(JR @ ds - r) ** 2 + lam * np.linalg.norm(ds) ** 2


free = np.where(np.diag(PT) > 0)[0]
Bf = JR[:, free]
ds_direct = np.zeros(n)
ds_direct[free] = np.linalg.solve(Bf.T @ Bf + lam * np.eye(len(free)), Bf.T @ r)
print(f"    ||P_T z - argmin_direct|| = {np.linalg.norm(PT @ z_I - ds_direct):.3e}")
print(f"    objective at P_T z {obj(PT @ z_I):.6f} vs direct {obj(ds_direct):.6f}")

print("\n[9] Neumann truncation: z_K -> M^-1 B^T r, worst-case rate (1-eta*lambda)^K")
M = B.T @ B + lam * np.eye(n)
eta = 1.0 / np.linalg.eigvalsh(M).max()
exact = np.linalg.solve(M, B.T @ r)
z = np.zeros(n)
G = np.eye(n) - eta * M
acc = np.zeros(n)
term = B.T @ r
for k in range(1, 65):
    acc = acc + term
    term = G @ term
    z = eta * acc
    if k in (1, 8, 16, 32, 64):
        print(f"    K={k:3d}  relative error {np.linalg.norm(z - exact) / np.linalg.norm(exact):.3e}")
print(f"    spectral radius of I-eta*M = {np.abs(np.linalg.eigvalsh(G)).max():.6f}  (<1 required)")
