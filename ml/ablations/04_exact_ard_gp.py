import csv, math, os
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_num_threads(2)

X_list, Y_list = [], []
with open(os.path.join(ROOT, "data", "dataset_LF.csv"), "r") as f:
    for r in csv.DictReader(f):
        P, v = float(r["P_W"]), float(r["v_mm_s"])
        X_list.append([P, v, P / v, P / math.sqrt(v)])
        Y_list.append([float(r["W_liq_um"]), float(r["D_liq_um"]), float(r["L_liq_um"])])

X = torch.tensor(X_list, dtype=torch.float64)
Y = torch.tensor(Y_list, dtype=torch.float64)

torch.manual_seed(42)
perm = torch.randperm(len(X))
tr_idx, te_idx = perm[:75], perm[75:]
X_tr, Y_tr, X_te, Y_te = X[tr_idx], Y[tr_idx], X[te_idx], Y[te_idx]

x_mean, x_std = X_tr.mean(0, keepdim=True), X_tr.std(0, keepdim=True).clamp(min=1e-8)
y_mean, y_std = Y_tr.mean(0, keepdim=True), Y_tr.std(0, keepdim=True).clamp(min=1e-8)
X_tr_n, Y_tr_n = (X_tr - x_mean) / x_std, (Y_tr - y_mean) / y_std
X_te_n = (X_te - x_mean) / x_std

class ExactARDGP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.log_ell = nn.Parameter(torch.zeros(d, dtype=torch.float64))
        self.log_sf = nn.Parameter(torch.zeros(1, dtype=torch.float64))
        self.log_sn = nn.Parameter(torch.tensor([-2.0], dtype=torch.float64))

    def kernel(self, A, B):
        ell = self.log_ell.exp()
        diff = (A[:, None, :] - B[None, :, :]) / ell
        return self.log_sf.exp() * torch.exp(-0.5 * (diff ** 2).sum(dim=-1))

    def nlml(self, Xtr, ytr):
        N = len(Xtr)
        K = self.kernel(Xtr, Xtr) + (self.log_sn.exp() + 1e-5) * torch.eye(N, dtype=torch.float64)
        L = torch.linalg.cholesky(K)
        alpha = torch.cholesky_solve(ytr[:, None], L)
        logdet = 2.0 * torch.diag(L).log().sum()
        return 0.5 * (ytr @ alpha[:, 0]) + 0.5 * logdet + 0.5 * N * math.log(2.0 * math.pi)

    @torch.no_grad()
    def predict(self, Xtr, ytr, Xte):
        N = len(Xtr)
        K = self.kernel(Xtr, Xtr) + (self.log_sn.exp() + 1e-5) * torch.eye(N, dtype=torch.float64)
        L = torch.linalg.cholesky(K)
        K_s = self.kernel(Xtr, Xte)
        K_ss = torch.diag(self.kernel(Xte, Xte)) + self.log_sn.exp()
        alpha = torch.cholesky_solve(ytr[:, None], L)
        mu = (K_s.T @ alpha)[:, 0]
        V = torch.linalg.solve_triangular(L, K_s, upper=False)
        var = (K_ss - (V ** 2).sum(dim=0)).clamp(min=1e-9)
        return mu, var.sqrt()

print("=== Pure-PyTorch Exact ARD Gaussian Process (Same 19 Test Cases) ===")
for j, col in enumerate(["W_liq [um]", "D_liq [um]", "L_liq [um]"]):
    gp = ExactARDGP(4)
    opt = torch.optim.Adam(gp.parameters(), lr=0.05)
    for _ in range(250):
        opt.zero_grad()
        loss = gp.nlml(X_tr_n, Y_tr_n[:, j])
        loss.backward()
        opt.step()

    mu_n, sd_n = gp.predict(X_tr_n, Y_tr_n[:, j], X_te_n)
    mu = mu_n * y_std[0, j] + y_mean[0, j]
    sd = sd_n * y_std[0, j]
    err = (mu - Y_te[:, j]).abs()
    rmse = ((mu - Y_te[:, j]) ** 2).mean().sqrt().item()
    cov2 = (err <= 2.0 * sd).float().mean().item() * 100.0
    print(f"  {col:12s} | GP RMSE = {rmse:5.2f} um | Mean Pred Std = {sd.mean():.2f} um | Within +-2*std: {cov2:.0f}%")
