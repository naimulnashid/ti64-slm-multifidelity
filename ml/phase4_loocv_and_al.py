import csv, math, os
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(2)

def feats(P, v):
    return [P, v, P / v, P / math.sqrt(v)]

# 1. Load all 94 LF rows and train 5-MLP LF ensemble prior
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
    p = torch.stack([m(Xn) * lfy_s + lfy_m for m in lf_ens], dim=0).mean(dim=0)
    return p.double()

# 2. Load 11 HF rows
hf_X, hf_Y = [], []
with open(os.path.join(ROOT, "data", "dataset_HF.csv")) as f:
    for r in csv.DictReader(f):
        hf_X.append(feats(float(r["P_W"]), float(r["v_mm_s"])))
        hf_Y.append([float(r["W_Tm_um"]), float(r["D_Tm_um"]), float(r["L_Tm_um"]), float(r["H_bead_um"])])

X_hf = torch.tensor(hf_X, dtype=torch.float64)   # (11, 4)
Y_hf = torch.tensor(hf_Y, dtype=torch.float64)   # (11, 4) -> W, D, L, H
Y_lf_at_hf = predict_lf(X_hf)                    # (11, 3) -> W_lf, D_lf, L_lf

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

    def fit(self, Xtr, ytr, steps=300):
        opt = torch.optim.Adam(self.parameters(), lr=0.05)
        N = len(Xtr)
        eye = torch.eye(N, dtype=torch.float64)
        for _ in range(steps):
            opt.zero_grad()
            K = self.kernel(Xtr, Xtr) + (self.log_sn.exp() + 1e-4) * eye
            L = torch.linalg.cholesky(K)
            alpha = torch.cholesky_solve(ytr[:, None], L)
            nlml = 0.5 * (ytr @ alpha[:, 0]) + torch.diag(L).log().sum() + 0.5 * N * math.log(2.0 * math.pi)
            nlml.backward()
            opt.step()

    @torch.no_grad()
    def predict(self, Xtr, ytr, Xte):
        N = len(Xtr)
        K = self.kernel(Xtr, Xtr) + (self.log_sn.exp() + 1e-4) * torch.eye(N, dtype=torch.float64)
        L = torch.linalg.cholesky(K)
        K_s = self.kernel(Xtr, Xte)
        K_ss = torch.diag(self.kernel(Xte, Xte)) + self.log_sn.exp()
        alpha = torch.cholesky_solve(ytr[:, None], L)
        mu = (K_s.T @ alpha)[:, 0]
        V = torch.linalg.solve_triangular(L, K_s, upper=False)
        var = (K_ss - (V ** 2).sum(dim=0)).clamp(min=1e-9)
        return mu, var.sqrt()

    @torch.no_grad()
    def posterior_std(self, Xobs, Xcand):
        N = len(Xobs)
        K = self.kernel(Xobs, Xobs) + (self.log_sn.exp() + 1e-4) * torch.eye(N, dtype=torch.float64)
        L = torch.linalg.cholesky(K)
        K_s = self.kernel(Xobs, Xcand)
        K_ss = torch.diag(self.kernel(Xcand, Xcand)) + self.log_sn.exp()
        V = torch.linalg.solve_triangular(L, K_s, upper=False)
        return (K_ss - (V ** 2).sum(dim=0)).clamp(min=1e-9).sqrt()

class MFNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, 3))
        self.bias = nn.Parameter(torch.zeros(1, 3))
        self.res = nn.Sequential(nn.Linear(7, 16), nn.Tanh(), nn.Linear(16, 3))

    def forward(self, x_n, ylf_n):
        return self.alpha * ylf_n + self.bias + self.res(torch.cat([x_n, ylf_n], dim=-1))

N = len(X_hf)
pred_lf_raw = Y_lf_at_hf.clone()
pred_hf_gp = torch.zeros(N, 4, dtype=torch.float64)
std_hf_gp  = torch.zeros(N, 4, dtype=torch.float64)
pred_mf_gp = torch.zeros(N, 4, dtype=torch.float64)
std_mf_gp  = torch.zeros(N, 4, dtype=torch.float64)
pred_mfnn  = torch.zeros(N, 3, dtype=torch.float64)

# 3. Strict 11-fold LOOCV
for i in range(N):
    tr = [k for k in range(N) if k != i]
    X_tr, X_te = X_hf[tr], X_hf[i:i+1]
    Y_tr = Y_hf[tr]
    Ylf_tr, Ylf_te = Y_lf_at_hf[tr], Y_lf_at_hf[i:i+1]

    xm, xs = X_tr.mean(0, keepdim=True), X_tr.std(0, keepdim=True).clamp(min=1e-8)
    X_tr_n, X_te_n = (X_tr - xm) / xs, (X_te - xm) / xs

    # HF-only GP (all 4 targets)
    for j in range(4):
        ym, ys = Y_tr[:, j].mean(), Y_tr[:, j].std().clamp(min=1e-8)
        gp = ExactARDGP(4)
        gp.fit(X_tr_n, (Y_tr[:, j] - ym) / ys)
        m, s = gp.predict(X_tr_n, (Y_tr[:, j] - ym) / ys, X_te_n)
        pred_hf_gp[i, j] = m[0] * ys + ym
        std_hf_gp[i, j]  = s[0] * ys

    # MF Residual GP (for W, D, L; H_bead uses HF GP directly)
    for j in range(3):
        res_tr = Y_tr[:, j] - Ylf_tr[:, j]
        rm, rs = res_tr.mean(), res_tr.std().clamp(min=1e-8)
        gp = ExactARDGP(4)
        gp.fit(X_tr_n, (res_tr - rm) / rs)
        m, s = gp.predict(X_tr_n, (res_tr - rm) / rs, X_te_n)
        pred_mf_gp[i, j] = Ylf_te[0, j] + (m[0] * rs + rm)
        std_mf_gp[i, j]  = s[0] * rs
    pred_mf_gp[i, 3], std_mf_gp[i, 3] = pred_hf_gp[i, 3], std_hf_gp[i, 3]

    # MFNN 5-seed Ensemble (W, D, L)
    ym3, ys3 = Y_tr[:, :3].mean(0, keepdim=True), Y_tr[:, :3].std(0, keepdim=True).clamp(min=1e-8)
    Ytr3_n = (Y_tr[:, :3] - ym3) / ys3
    Ylf_tr_n = (Ylf_tr - ym3) / ys3
    Ylf_te_n = (Ylf_te - ym3) / ys3
    ens_p = []
    for sd in range(5):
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

def metrics(name, pred, true, sd=None):
    print(f"\n=== {name} (11-Fold LOOCV) ===")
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

metrics("Raw LF Prior (solidFoam)", pred_lf_raw, Y_hf[:, :3])
metrics("HF-only ARD GP", pred_hf_gp, Y_hf, std_hf_gp)
metrics("PyTorch MFNN Ensemble", pred_mfnn, Y_hf[:, :3])
metrics("PyTorch Multi-Fidelity Residual GP", pred_mf_gp, Y_hf, std_mf_gp)

# 4. Sequential Batch Bayesian Active Learning for next 3 HF runs
xm, xs = X_hf.mean(0, keepdim=True), X_hf.std(0, keepdim=True).clamp(min=1e-8)
X_obs_n = (X_hf - xm) / xs

# Fit full MF Residual GPs on all 11 HF points
gps_full = []
scales = []
for j in range(4):
    target = (Y_hf[:, j] - Y_lf_at_hf[:, j]) if j < 3 else Y_hf[:, j]
    tm, ts = target.mean(), target.std().clamp(min=1e-8)
    gp = ExactARDGP(4)
    gp.fit(X_obs_n, (target - tm) / ts, steps=350)
    gps_full.append(gp)
    scales.append(ts.item())

cand_raw = []
for P in range(50, 305, 10):
    for v in range(500, 2550, 50):
        if P / v <= 0.30001:
            # Skip points within 15W & 150mm/s of existing 11 HF runs
            if any(abs(P - r[0].item()) <= 15 and abs(v - r[1].item()) <= 150 for r in X_hf):
                continue
            cand_raw.append(feats(float(P), float(v)))

C_t = torch.tensor(cand_raw, dtype=torch.float64)
C_n = (C_t - xm) / xs

print("\n=== Top 3 Sequential Active Learning Picks (Max Multi-Target Uncertainty) ===")
X_seq = X_obs_n.clone()
picks = []
for step in range(1, 4):
    # Sum normalized std across W, D, L, H
    tot_var = torch.zeros(len(C_n), dtype=torch.float64)
    stds_per_target = []
    for j, gp in enumerate(gps_full):
        s_j = gp.posterior_std(X_seq, C_n) * scales[j]
        stds_per_target.append(s_j)
        tot_var += (s_j / Y_hf[:, j].std()) ** 2
    score = tot_var.sqrt()
    best_i = torch.argmax(score).item()
    P_p, v_p = cand_raw[best_i][0], cand_raw[best_i][1]
    picks.append((P_p, v_p))
    print(f"  AL #{step}: P={P_p:.0f} W, v={v_p:.0f} mm/s (EDL={P_p/v_p:.3f}) | "
          f"std(W)={stds_per_target[0][best_i]:.1f}, std(D)={stds_per_target[1][best_i]:.1f}, "
          f"std(L)={stds_per_target[2][best_i]:.1f}, std(H)={stds_per_target[3][best_i]:.1f} um")
    X_seq = torch.cat([X_seq, C_n[best_i:best_i+1]], dim=0)
