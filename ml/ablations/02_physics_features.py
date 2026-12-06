import csv, math, os
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ML_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(2)
torch.manual_seed(42)

X_list, Y_list = [], []
with open(os.path.join(ROOT, "data", "dataset_LF.csv"), "r") as f:
    for r in csv.DictReader(f):
        P, v = float(r["P_W"]), float(r["v_mm_s"])
        X_list.append([P, v, P / v, P / math.sqrt(v)])  # 4 physics features!
        Y_list.append([float(r["W_liq_um"]), float(r["D_liq_um"]), float(r["L_liq_um"])])

X = torch.tensor(X_list, dtype=torch.float32)
Y = torch.tensor(Y_list, dtype=torch.float32)

# Exact same 75/19 split as baseline ablation
perm = torch.randperm(len(X))
tr_idx, te_idx = perm[:75], perm[75:]
X_tr, Y_tr = X[tr_idx], Y[tr_idx]
X_te, Y_te = X[te_idx], Y[te_idx]

x_mean, x_std = X_tr.mean(0, keepdim=True), X_tr.std(0, keepdim=True).clamp(min=1e-8)
y_mean, y_std = Y_tr.mean(0, keepdim=True), Y_tr.std(0, keepdim=True).clamp(min=1e-8)
X_tr_n, Y_tr_n = (X_tr - x_mean) / x_std, (Y_tr - y_mean) / y_std
X_te_n = (X_te - x_mean) / x_std

model = nn.Sequential(
    nn.Linear(4, 32), nn.Tanh(),
    nn.Linear(32, 32), nn.Tanh(),
    nn.Linear(32, 3)
)
opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
loss_fn = nn.MSELoss()

for _ in range(2000):
    opt.zero_grad()
    loss = loss_fn(model(X_tr_n), Y_tr_n)
    loss.backward()
    opt.step()

model.eval()
with torch.no_grad():
    pred = model(X_te_n) * y_std + y_mean

print("=== PyTorch MLP + Physics Features [P, v, P/v, P/sqrt(v)] (Same 19 Test Cases) ===")
for j, col in enumerate(["W_liq [um]", "D_liq [um]", "L_liq [um]"]):
    err = pred[:, j] - Y_te[:, j]
    mae = err.abs().mean().item()
    rmse = (err ** 2).mean().sqrt().item()
    r2 = 1.0 - (err ** 2).sum().item() / ((Y_te[:, j] - Y_te[:, j].mean()) ** 2).sum().item()
    print(f"  {col:12s} | MAE = {mae:5.2f} um | RMSE = {rmse:5.2f} um | R2 = {r2:.4f}")

torch.save({
    "state_dict": model.state_dict(),
    "x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std
}, os.path.join(ML_DIR, "lf_surrogate_phys.pt"))
