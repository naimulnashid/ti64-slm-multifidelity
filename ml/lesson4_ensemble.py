import csv, math, os
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(2)

X_list, Y_list = [], []
with open(os.path.join(ROOT, "data", "dataset_LF.csv"), "r") as f:
    for r in csv.DictReader(f):
        P, v = float(r["P_W"]), float(r["v_mm_s"])
        X_list.append([P, v, P / v, P / math.sqrt(v)])
        Y_list.append([float(r["W_liq_um"]), float(r["D_liq_um"]), float(r["L_liq_um"])])

X = torch.tensor(X_list, dtype=torch.float32)
Y = torch.tensor(Y_list, dtype=torch.float32)

torch.manual_seed(42)
perm = torch.randperm(len(X))
tr_idx, te_idx = perm[:75], perm[75:]
X_tr, Y_tr, X_te, Y_te = X[tr_idx], Y[tr_idx], X[te_idx], Y[te_idx]

x_mean, x_std = X_tr.mean(0, keepdim=True), X_tr.std(0, keepdim=True).clamp(min=1e-8)
y_mean, y_std = Y_tr.mean(0, keepdim=True), Y_tr.std(0, keepdim=True).clamp(min=1e-8)
X_tr_n, Y_tr_n = (X_tr - x_mean) / x_std, (Y_tr - y_mean) / y_std
X_te_n = (X_te - x_mean) / x_std

# Train K=10 independent MLPs with different random seeds
ensemble = []
for seed in range(10):
    torch.manual_seed(100 + seed)
    m = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 3))
    opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=1e-4)
    for _ in range(1500):
        opt.zero_grad()
        loss = ((m(X_tr_n) - Y_tr_n) ** 2).mean()
        loss.backward()
        opt.step()
    m.eval()
    ensemble.append(m)

with torch.no_grad():
    preds = torch.stack([m(X_te_n) * y_std + y_mean for m in ensemble], dim=0)  # (10, 19, 3)
    mu = preds.mean(dim=0)
    sd = preds.std(dim=0)

print("=== 10-Model PyTorch Deep Ensemble (19 Unseen Test Cases) ===")
for j, col in enumerate(["W_liq [um]", "D_liq [um]", "L_liq [um]"]):
    err = (mu[:, j] - Y_te[:, j]).abs()
    rmse = ((mu[:, j] - Y_te[:, j]) ** 2).mean().sqrt().item()
    cov2 = (err <= 2.0 * sd[:, j]).float().mean().item() * 100.0
    print(f"  {col:12s} | Ensemble RMSE = {rmse:5.2f} um | Mean Pred Std = {sd[:, j].mean():.2f} um | Within +-2*std: {cov2:.0f}%")

# Active Learning scan over feasible (P, v) grid
grid = []
for P in range(50, 305, 10):
    for v in range(500, 2550, 50):
        if P / v <= 0.30:
            grid.append([float(P), float(v), P / v, P / math.sqrt(v)])
G = torch.tensor(grid, dtype=torch.float32)
G_n = (G - x_mean) / x_std
with torch.no_grad():
    g_preds = torch.stack([m(G_n) * y_std + y_mean for m in ensemble], dim=0)
    g_sd = g_preds.std(dim=0)  # (N_grid, 3)
    rel_unc = (g_sd / y_std).mean(dim=1)  # normalized uncertainty across W, D, L
top_i = torch.argmax(rel_unc).item()
print(f"\nHighest-uncertainty grid point: P={grid[top_i][0]:.0f} W, v={grid[top_i][1]:.0f} mm/s (EDL={grid[top_i][2]:.3f}) | D std={g_sd[top_i, 1]:.2f} um")
