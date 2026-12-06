import csv, math, os
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(4)

def feats(P, v):
    return [P, v, P / v, P / math.sqrt(v)]

class ExactARDGP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.log_ell = nn.Parameter(torch.zeros(d, dtype=torch.float64))
        self.log_sf = nn.Parameter(torch.zeros(1, dtype=torch.float64))
        self.log_sn = nn.Parameter(torch.tensor([-2.5], dtype=torch.float64))

    def kernel(self, A, B):
        ell = self.log_ell.exp().clamp(min=0.05, max=20.0)
        diff = (A[:, None, :] - B[None, :, :]) / ell
        return self.log_sf.exp() * torch.exp(-0.5 * (diff ** 2).sum(dim=-1))

    def fit(self, Xtr, ytr, steps=400):
        opt = torch.optim.Adam(self.parameters(), lr=0.05)
        eye = torch.eye(len(Xtr), dtype=torch.float64)
        for _ in range(steps):
            opt.zero_grad()
            K = self.kernel(Xtr, Xtr) + (self.log_sn.exp() + 1e-4) * eye
            L = torch.linalg.cholesky(K)
            alpha = torch.cholesky_solve(ytr[:, None], L)
            nlml = 0.5 * (ytr @ alpha[:, 0]) + torch.diag(L).log().sum() + 0.5 * len(Xtr) * math.log(2.0 * math.pi)
            nlml.backward()
            opt.step()

    @torch.no_grad()
    def predict(self, Xtr, ytr, Xte):
        K = self.kernel(Xtr, Xtr) + (self.log_sn.exp() + 1e-4) * torch.eye(len(Xtr), dtype=torch.float64)
        L = torch.linalg.cholesky(K)
        K_s = self.kernel(Xtr, Xte)
        K_ss = torch.diag(self.kernel(Xte, Xte)) + self.log_sn.exp()
        alpha = torch.cholesky_solve(ytr[:, None], L)
        mu = (K_s.T @ alpha)[:, 0]
        V = torch.linalg.solve_triangular(L, K_s, upper=False)
        var = (K_ss - (V ** 2).sum(dim=0)).clamp(min=1e-9)
        return mu, var.sqrt()

class MFNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, 3))
        self.bias = nn.Parameter(torch.zeros(1, 3))
        self.res = nn.Sequential(nn.Linear(7, 16), nn.Tanh(), nn.Linear(16, 3))

    def forward(self, x_n, ylf_n):
        return self.alpha * ylf_n + self.bias + self.res(torch.cat([x_n, ylf_n], dim=-1))

# 1. Load saved multi-fidelity bundle
B = torch.load(os.path.join(HERE, "mf_surrogate_bundle.pt"), weights_only=False)
X_hf, Y_hf, Y_lf_hf = B["X_hf"], B["Y_hf"], B["Y_lf_at_hf"]
hf_xm, hf_xs = B["hf_xm"], B["hf_xs"]
ym3, ys3 = B["ym3"], B["ys3"]
lfx_m, lfx_s, lfy_m, lfy_s = B["lfx_m"], B["lfx_s"], B["lfy_m"], B["lfy_s"]

lf_models = []
for sd in B["lf_ens"]:
    m = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 3))
    m.load_state_dict(sd); m.eval()
    lf_models.append(m)

mfnn_models = []
for sd in B["mfnn_ens"]:
    m = MFNN(); m.load_state_dict(sd); m.eval()
    mfnn_models.append(m)

res_gps = []
for item in B["res_gps"]:
    gp = ExactARDGP(4); gp.load_state_dict(item["state_dict"]); gp.eval()
    res_gps.append((gp, item["tm"], item["ts"], item["y_norm"]))

# Also fit champion HF-only ARD GPs for W, D, L (to match LOOCV winners)
X_hf_n = (X_hf - hf_xm) / hf_xs
hf_gps = []
for j in range(3):
    ym, ys = Y_hf[:, j].mean(), Y_hf[:, j].std().clamp(min=1e-8)
    gp = ExactARDGP(4)
    gp.fit(X_hf_n, (Y_hf[:, j] - ym) / ys, steps=400)
    hf_gps.append((gp, ym, ys, (Y_hf[:, j] - ym) / ys))

@torch.no_grad()
def predict_all(P_arr, v_arr):
    X_raw = torch.tensor([feats(float(P), float(v)) for P, v in zip(P_arr, v_arr)], dtype=torch.float64)
    Xn = (X_raw - hf_xm) / hf_xs
    Xn_lf = (X_raw.float() - lfx_m) / lfx_s
    Y_lf = torch.stack([m(Xn_lf) * lfy_s + lfy_m for m in lf_models], dim=0).mean(dim=0).double()

    Ylf_n = (Y_lf - ym3) / ys3
    Y_mfnn = torch.stack([m(Xn.float(), Ylf_n.float()).double() * ys3 + ym3 for m in mfnn_models], dim=0).mean(dim=0)

    Y_resgp = torch.zeros(len(X_raw), 4, dtype=torch.float64)
    S_resgp = torch.zeros(len(X_raw), 4, dtype=torch.float64)
    for j, (gp, tm, ts, yn) in enumerate(res_gps):
        mu, sd = gp.predict(X_hf_n, yn, Xn)
        Y_resgp[:, j] = (Y_lf[:, j] if j < 3 else 0.0) + (mu * ts + tm)
        S_resgp[:, j] = sd * ts

    Y_hfgp = torch.zeros(len(X_raw), 3, dtype=torch.float64)
    S_hfgp = torch.zeros(len(X_raw), 3, dtype=torch.float64)
    for j, (gp, ym, ys, yn) in enumerate(hf_gps):
        mu, sd = gp.predict(X_hf_n, yn, Xn)
        Y_hfgp[:, j] = mu * ys + ym
        S_hfgp[:, j] = sd * ys

    # Champion predictions: W=HF-GP, D=Hybrid(0.5 MFNN + 0.5 ResGP), L=HF-GP
    W_pred = Y_hfgp[:, 0]
    D_pred = 0.5 * Y_mfnn[:, 1] + 0.5 * Y_resgp[:, 1]
    L_pred = Y_hfgp[:, 2]
    return W_pred, D_pred, L_pred, S_hfgp[:, 0], S_resgp[:, 1], Y_lf

# 2. Validate against all 49 Vaglio SEM points
vag = list(csv.DictReader(open(os.path.join(ROOT, "data", "vaglio_49.csv"))))
hf_pairs = {(round(float(x[0]), 1), round(float(x[1]), 1)) for x in X_hf}

P_v = [float(r["P_W"]) for r in vag]
v_v = [float(r["v_mm_s"]) for r in vag]
W_exp = torch.tensor([float(r["W_um"]) for r in vag], dtype=torch.float64)
D_exp = torch.tensor([float(r["D_um"]) for r in vag], dtype=torch.float64)
W_p, D_p, L_p, W_sd, D_sd, Y_lf_v = predict_all(P_v, v_v)

unseen_mask = torch.tensor([(round(P, 1), round(v, 1)) not in hf_pairs for P, v in zip(P_v, v_v)])
print(f"=== Vaglio SEM Validation (All {len(vag)} points | {int(unseen_mask.sum())} purely UNSEEN by HF!) ===")
for label, mask in [("All 49 Vaglio", torch.ones(len(vag), dtype=torch.bool)),
                    ("37 Unseen Vaglio", unseen_mask),
                    ("EDL <= 0.20 (43 pts)", torch.tensor([float(r['EDL_J_mm']) <= 0.2001 for r in vag]))]:
    w_err = (W_p[mask] - W_exp[mask]).abs()
    d_err = (D_p[mask] - D_exp[mask]).abs()
    w_lf_err = (Y_lf_v[mask, 0] - W_exp[mask]).abs()
    d_lf_err = (Y_lf_v[mask, 1] - D_exp[mask]).abs()
    print(f"  {label:20s} | Surrogate W MAE={w_err.mean():.1f} um (LF={w_lf_err.mean():.1f}) | "
          f"Surrogate D MAE={d_err.mean():.1f} um (LF={d_lf_err.mean():.1f})")

print("\n=== By Vaglio EDL Regime ===")
for reg in ["I/II_balling (<0.05)", "II/III_discont (0.05-0.10)", "III_irregular (0.10-0.20)", "IV_conduction (0.20-0.40)"]:
    m = torch.tensor([r["EDL_regime"] == reg for r in vag])
    if m.sum() == 0: continue
    print(f"  {reg:28s} (n={int(m.sum()):2d}) | W MAE={(W_p[m]-W_exp[m]).abs().mean():.1f} um | "
          f"D MAE={(D_p[m]-D_exp[m]).abs().mean():.1f} um (D_lf MAE={(Y_lf_v[m,1]-D_exp[m]).abs().mean():.1f})")

with open(os.path.join(ROOT, "data", "vaglio_49_predictions.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["P_W", "v_mm_s", "EDL", "regime", "in_HF", "W_exp", "W_surr", "W_lf", "D_exp", "D_surr", "D_lf", "L_surr"])
    for i, r in enumerate(vag):
        w.writerow([r["P_W"], r["v_mm_s"], r["EDL_J_mm"], r["EDL_regime"], not unseen_mask[i].item(),
                    f"{W_exp[i]:.2f}", f"{W_p[i]:.2f}", f"{Y_lf_v[i,0]:.2f}",
                    f"{D_exp[i]:.2f}", f"{D_p[i]:.2f}", f"{Y_lf_v[i,1]:.2f}", f"{L_p[i]:.2f}"])

# 3. Fig 2: Vaglio SEM Validation Plot
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=180)
reg_colors = {
    "I/II_balling (<0.05)": "#d62728",
    "II/III_discont (0.05-0.10)": "#ff7f0e",
    "III_irregular (0.10-0.20)": "#2ca02c",
    "IV_conduction (0.20-0.40)": "#9467bd"
}
for j, (ax, exp, pred, lf, sd, title) in enumerate([
    (axes[0], W_exp, W_p, Y_lf_v[:, 0], W_sd, "Melt Pool Width W vs. Vaglio SEM (49 pts)"),
    (axes[1], D_exp, D_p, Y_lf_v[:, 1], D_sd, "Melt Pool Depth D vs. Vaglio SEM (49 pts)")
]):
    lo, hi = 0, max(exp.max().item(), pred.max().item()) * 1.08
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="1:1 Parity")
    ax.scatter(exp.numpy(), lf.numpy(), marker="x", c="gray", alpha=0.45, s=35, label="Raw solidFoam LF")
    for reg, col in reg_colors.items():
        m = np.array([r["EDL_regime"] == reg for r in vag])
        m_un = m & unseen_mask.numpy()
        m_hf = m & (~unseen_mask.numpy())
        if m_un.any():
            ax.scatter(exp.numpy()[m_un], pred.numpy()[m_un], c=col, marker="o", s=45, alpha=0.85, label=f"{reg} (unseen)")
        if m_hf.any():
            ax.scatter(exp.numpy()[m_hf], pred.numpy()[m_hf], c=col, marker="*", s=130, edgecolor="k", lw=0.7)
    ax.set_title(title)
    ax.set_xlabel("Vaglio et al. (2020) SEM [um]")
    ax.set_ylabel("PyTorch Multi-Fidelity Surrogate [um]")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.grid(True, alpha=0.25)
    if j == 0:
        ax.legend(fontsize=7.5, loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(ROOT, "figures", "fig2_vaglio_validation.png"))

# 4. Fig 3: 2D P-v Process Map (EDL <= 0.30)
Pg = np.linspace(50, 300, 101)
vg = np.linspace(500, 2500, 101)
PP, VV = np.meshgrid(Pg, vg)
mask_feas = (PP / VV) <= 0.30
Wp, Dp, Lp, Wsd, Dsd, _ = predict_all(PP.ravel(), VV.ravel())
Wp = np.where(mask_feas, Wp.numpy().reshape(PP.shape), np.nan)
Dp = np.where(mask_feas, Dp.numpy().reshape(PP.shape), np.nan)
AR = Dp / np.maximum(Wp, 1.0)
Dsd = np.where(mask_feas, Dsd.numpy().reshape(PP.shape), np.nan)

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=180)
for ax, Z, title, cmap in [
    (axes[0], Dp, "Predicted Depth D [um] + Print Regimes", "viridis"),
    (axes[1], Wp, "Predicted Width W [um]", "plasma"),
    (axes[2], Dsd, "Hybrid GP Uncertainty std(D) [um]", "magma"),
]:
    cf = ax.contourf(VV, PP, Z, levels=18, cmap=cmap)
    plt.colorbar(cf, ax=ax)
    if title.startswith("Predicted Depth"):
        cs1 = ax.contour(VV, PP, Dp, levels=[25.0], colors=["white"], linewidths=1.8, linestyles="--")
        ax.clabel(cs1, fmt="D=25um (LoF)", fontsize=8)
        cs2 = ax.contour(VV, PP, AR, levels=[1.0], colors=["cyan"], linewidths=1.8, linestyles="-")
        ax.clabel(cs2, fmt="D/W=1.0 (Keyhole)", fontsize=8)
    # Mark HF points
    for r, src in zip(X_hf.numpy(), [row["source"] for row in csv.DictReader(open(os.path.join(ROOT, "data", "dataset_HF.csv")))]):
        mk = "^" if src == "active_learning" else ("*" if src == "anchor" else "o")
        ax.scatter(r[1], r[0], marker=mk, c="white", edgecolor="k", s=70 if mk != "*" else 120, zorder=5)
    # EDL=0.30 boundary line
    v_line = np.linspace(500, 1000, 50)
    ax.plot(v_line, 0.30 * v_line, "r--", lw=1.5, label="EDL = 0.30 J/mm")
    ax.set_xlabel("Scan Speed v [mm/s]")
    ax.set_ylabel("Laser Power P [W]")
    ax.set_title(title)
    ax.grid(True, alpha=0.2)

plt.tight_layout()
plt.savefig(os.path.join(ROOT, "figures", "fig3_process_map.png"))
print("Saved fig2_vaglio_validation.png, fig3_process_map.png, vaglio_49_predictions.csv")
