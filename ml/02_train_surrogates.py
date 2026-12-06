import csv, math, os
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

# 1. Load all 94 LF rows & train 5-seed LF Physics MLP Ensemble
lf_X, lf_Y = [], []
with open(os.path.join(ROOT, "data", "dataset_LF.csv")) as f:
    for r in csv.DictReader(f):
        lf_X.append(feats(float(r["P_W"]), float(r["v_mm_s"])))
        lf_Y.append([float(r["W_liq_um"]), float(r["D_liq_um"]), float(r["L_liq_um"])])

lf_X_t = torch.tensor(lf_X, dtype=torch.float32)
lf_Y_t = torch.tensor(lf_Y, dtype=torch.float32)
lfx_m, lfx_s = lf_X_t.mean(0, keepdim=True), lf_X_t.std(0, keepdim=True).clamp(min=1e-8)
lfy_m, lfy_s = lf_Y_t.mean(0, keepdim=True), lf_Y_t.std(0, keepdim=True).clamp(min=1e-8)
lf_Xn, lf_Yn = (lf_X_t - lfx_m) / lfx_s, (lf_Y_t - lfy_m) / lfy_s

lf_ens = []
for sd in range(5):
    torch.manual_seed(10 + sd)
    m = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 3))
    opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=1e-4)
    for _ in range(1800):
        opt.zero_grad()
        loss = ((m(lf_Xn) - lf_Yn) ** 2).mean()
        loss.backward()
        opt.step()
    m.eval()
    lf_ens.append(m)

@torch.no_grad()
def predict_lf(X_raw_f64):
    Xn = (X_raw_f64.float() - lfx_m) / lfx_s
    return torch.stack([m(Xn) * lfy_s + lfy_m for m in lf_ens], dim=0).mean(dim=0).double()

# 2. Load all 14 HF rows
hf_X, hf_Y, hf_src = [], [], []
with open(os.path.join(ROOT, "data", "dataset_HF.csv")) as f:
    for r in csv.DictReader(f):
        hf_X.append(feats(float(r["P_W"]), float(r["v_mm_s"])))
        hf_Y.append([float(r["W_Tm_um"]), float(r["D_Tm_um"]), float(r["L_Tm_um"]), float(r["H_bead_um"])])
        hf_src.append(r["source"])

X_hf = torch.tensor(hf_X, dtype=torch.float64)
Y_hf = torch.tensor(hf_Y, dtype=torch.float64)
Y_lf_at_hf = predict_lf(X_hf)
N = len(X_hf)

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

    def fit(self, Xtr, ytr, steps=350):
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

# 3. 14-Fold LOOCV
pred_hf_gp = torch.zeros(N, 4, dtype=torch.float64)
std_hf_gp  = torch.zeros(N, 4, dtype=torch.float64)
pred_mf_gp = torch.zeros(N, 4, dtype=torch.float64)
std_mf_gp  = torch.zeros(N, 4, dtype=torch.float64)
pred_mfnn  = torch.zeros(N, 3, dtype=torch.float64)

for i in range(N):
    tr = [k for k in range(N) if k != i]
    X_tr, X_te = X_hf[tr], X_hf[i:i+1]
    Y_tr = Y_hf[tr]
    Ylf_tr, Ylf_te = Y_lf_at_hf[tr], Y_lf_at_hf[i:i+1]

    xm, xs = X_tr.mean(0, keepdim=True), X_tr.std(0, keepdim=True).clamp(min=1e-8)
    X_tr_n, X_te_n = (X_tr - xm) / xs, (X_te - xm) / xs

    for j in range(4):
        ym, ys = Y_tr[:, j].mean(), Y_tr[:, j].std().clamp(min=1e-8)
        gp = ExactARDGP(4)
        gp.fit(X_tr_n, (Y_tr[:, j] - ym) / ys)
        m, s = gp.predict(X_tr_n, (Y_tr[:, j] - ym) / ys, X_te_n)
        pred_hf_gp[i, j] = m[0] * ys + ym
        std_hf_gp[i, j]  = s[0] * ys

    for j in range(3):
        res_tr = Y_tr[:, j] - Ylf_tr[:, j]
        rm, rs = res_tr.mean(), res_tr.std().clamp(min=1e-8)
        gp = ExactARDGP(4)
        gp.fit(X_tr_n, (res_tr - rm) / rs)
        m, s = gp.predict(X_tr_n, (res_tr - rm) / rs, X_te_n)
        pred_mf_gp[i, j] = Ylf_te[0, j] + (m[0] * rs + rm)
        std_mf_gp[i, j]  = s[0] * rs
    pred_mf_gp[i, 3], std_mf_gp[i, 3] = pred_hf_gp[i, 3], std_hf_gp[i, 3]

    ym3, ys3 = Y_tr[:, :3].mean(0, keepdim=True), Y_tr[:, :3].std(0, keepdim=True).clamp(min=1e-8)
    Ytr3_n, Ylf_tr_n, Ylf_te_n = (Y_tr[:, :3] - ym3) / ys3, (Ylf_tr - ym3) / ys3, (Ylf_te - ym3) / ys3
    ens_p = []
    for sd in range(8):
        torch.manual_seed(200 + sd)
        net = MFNN()
        opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=2e-2)
        for _ in range(1200):
            opt.zero_grad()
            loss = ((net(X_tr_n.float(), Ylf_tr_n.float()) - Ytr3_n.float()) ** 2).mean()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            ens_p.append(net(X_te_n.float(), Ylf_te_n.float()).double() * ys3 + ym3)
    pred_mfnn[i] = torch.stack(ens_p, dim=0).mean(dim=0)[0]

pred_hybrid = 0.5 * pred_mfnn + 0.5 * pred_mf_gp[:, :3]

def report(name, pred, true, sd=None):
    print(f"\n=== {name} (14-Fold LOOCV) ===")
    cols = ["W [um]", "D [um]", "L [um]", "H_bead [um]"][:pred.shape[1]]
    for j, col in enumerate(cols):
        err = pred[:, j] - true[:, j]
        mae = err.abs().mean().item()
        rmse = (err ** 2).mean().sqrt().item()
        r2 = 1.0 - (err ** 2).sum().item() / ((true[:, j] - true[:, j].mean()) ** 2).sum().item()
        extra = ""
        if sd is not None:
            cov = (err.abs() <= 2.0 * sd[:, j]).float().mean().item() * 100.0
            extra = f" | +-2s Cov = {cov:3.0f}%"
        print(f"  {col:12s} | MAE = {mae:5.2f} um | RMSE = {rmse:5.2f} um | R2 = {r2:6.4f}{extra}")

report("Raw LF Prior (solidFoam)", Y_lf_at_hf, Y_hf[:, :3])
report("HF-only ARD GP", pred_hf_gp, Y_hf, std_hf_gp)
report("PyTorch MFNN (8-seed Ensemble)", pred_mfnn, Y_hf[:, :3])
report("PyTorch Multi-Fidelity Residual GP", pred_mf_gp, Y_hf, std_mf_gp)
report("Hybrid MF (50% MFNN + 50% ResGP)", pred_hybrid, Y_hf[:, :3], std_mf_gp[:, :3])

# 4. Train final full-data models on all 14 HF + 94 LF runs
xm, xs = X_hf.mean(0, keepdim=True), X_hf.std(0, keepdim=True).clamp(min=1e-8)
X_hf_n = (X_hf - xm) / xs

res_gps = []
for j in range(4):
    target = (Y_hf[:, j] - Y_lf_at_hf[:, j]) if j < 3 else Y_hf[:, j]
    tm, ts = target.mean(), target.std().clamp(min=1e-8)
    gp = ExactARDGP(4)
    gp.fit(X_hf_n, (target - tm) / ts, steps=400)
    res_gps.append({"state_dict": gp.state_dict(), "tm": tm, "ts": ts, "y_norm": (target - tm) / ts})

ym3, ys3 = Y_hf[:, :3].mean(0, keepdim=True), Y_hf[:, :3].std(0, keepdim=True).clamp(min=1e-8)
Yhf3_n, Ylf_n = (Y_hf[:, :3] - ym3) / ys3, (Y_lf_at_hf - ym3) / ys3
mfnn_ens = []
for sd in range(10):
    torch.manual_seed(300 + sd)
    net = MFNN()
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=2e-2)
    for _ in range(1200):
        opt.zero_grad()
        loss = ((net(X_hf_n.float(), Ylf_n.float()) - Yhf3_n.float()) ** 2).mean()
        loss.backward()
        opt.step()
    net.eval()
    mfnn_ens.append(net.state_dict())

bundle_path = os.path.join(HERE, "mf_surrogate_bundle.pt")
torch.save({
    "lf_ens": [m.state_dict() for m in lf_ens],
    "lfx_m": lfx_m, "lfx_s": lfx_s, "lfy_m": lfy_m, "lfy_s": lfy_s,
    "X_hf": X_hf, "Y_hf": Y_hf, "Y_lf_at_hf": Y_lf_at_hf,
    "hf_xm": xm, "hf_xs": xs, "ym3": ym3, "ys3": ys3,
    "res_gps": res_gps, "mfnn_ens": mfnn_ens,
}, bundle_path)
print(f"\nSaved final surrogate bundle to {bundle_path}")

# 5. Plot Fig 1: 14-Fold LOOCV Parity Plots
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=160)
titles = ["Melt Pool Width W [um]", "Melt Pool Depth D [um]", "Melt Pool Length L [um]"]
colors = {"anchor": "#1f77b4", "space_fill": "#2ca02c", "active_learning": "#d62728"}
labels_map = {"anchor": "Anchors (3)", "space_fill": "Space-Fill (8)", "active_learning": "Active Learning (3)"}

for j, ax in enumerate(axes):
    yt = Y_hf[:, j].numpy()
    yp = pred_hybrid[:, j].numpy()
    sd = std_mf_gp[:, j].numpy()
    ylf = Y_lf_at_hf[:, j].numpy()
    lo, hi = min(yt.min(), yp.min(), ylf.min()) * 0.9, max(yt.max(), yp.max(), ylf.max()) * 1.08
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="1:1 Parity")
    ax.scatter(yt, ylf, marker="x", c="gray", alpha=0.55, s=45, label="Raw LF (solidFoam)")
    for src in ["anchor", "space_fill", "active_learning"]:
        idx = [k for k, s in enumerate(hf_src) if s == src]
        ax.errorbar(yt[idx], yp[idx], yerr=2.0*sd[idx], fmt="o", color=colors[src],
                    ms=6, capsize=3, elinewidth=1.2, label=labels_map[src])
    rmse = math.sqrt(((yp - yt) ** 2).mean())
    r2 = 1.0 - ((yp - yt) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
    ax.set_title(f"{titles[j]}\nHybrid LOOCV: RMSE={rmse:.1f} um, R2={r2:.3f}")
    ax.set_xlabel("True HF laserbeamFoam [um]")
    ax.set_ylabel("LOOCV Predicted [um]")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.grid(True, alpha=0.25)
    if j == 0:
        ax.legend(fontsize=8, loc="upper left")

plt.tight_layout()
fig1_path = os.path.join(ROOT, "figures", "fig1_loocv_parity.png")
plt.savefig(fig1_path)
print(f"Saved {fig1_path}")
