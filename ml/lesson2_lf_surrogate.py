import csv, os
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Keep CPU light so OpenFOAM keeps full speed
torch.set_num_threads(2)
torch.manual_seed(42)

# 1. Load dataset_LF.csv into plain Python lists -> PyTorch Tensors
X_list, Y_list = [], []
with open(os.path.join(ROOT, "data", "dataset_LF.csv"), "r") as f:
    for r in csv.DictReader(f):
        X_list.append([float(r["P_W"]), float(r["v_mm_s"])])
        Y_list.append([float(r["W_liq_um"]), float(r["D_liq_um"]), float(r["L_liq_um"])])

X = torch.tensor(X_list, dtype=torch.float32)  # shape: (94, 2)
Y = torch.tensor(Y_list, dtype=torch.float32)  # shape: (94, 3)

# 2. Split Train (80%) / Test (20%) BEFORE fitting any scaler (zero leakage!)
perm = torch.randperm(len(X))
n_train = int(0.8 * len(X))
tr_idx, te_idx = perm[:n_train], perm[n_train:]

X_tr, Y_tr = X[tr_idx], Y[tr_idx]
X_te, Y_te = X[te_idx], Y[te_idx]

# Standardize using ONLY training statistics
x_mean, x_std = X_tr.mean(dim=0, keepdim=True), X_tr.std(dim=0, keepdim=True).clamp(min=1e-8)
y_mean, y_std = Y_tr.mean(dim=0, keepdim=True), Y_tr.std(dim=0, keepdim=True).clamp(min=1e-8)

X_tr_n = (X_tr - x_mean) / x_std
Y_tr_n = (Y_tr - y_mean) / y_std
X_te_n = (X_te - x_mean) / x_std

def train_model(model, epochs=1500, lr=0.01):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for ep in range(1, epochs + 1):
        optimizer.zero_grad()              # Step 1: clear old gradients
        pred_n = model(X_tr_n)             # Step 2: forward pass (guess)
        loss = loss_fn(pred_n, Y_tr_n)     # Step 3: compute MSE error
        loss.backward()                    # Step 4: autograd computes slopes
        optimizer.step()                   # Step 5: Adam updates weights
    return model

def evaluate(name, model):
    model.eval()
    with torch.no_grad():
        pred = model(X_te_n) * y_std + y_mean  # unscale back to micrometers
    print(f"\n=== {name} (Unseen Test Set: {len(Y_te)} cases) ===")
    for j, col in enumerate(["W_liq [um]", "D_liq [um]", "L_liq [um]"]):
        err = pred[:, j] - Y_te[:, j]
        mae = err.abs().mean().item()
        rmse = (err ** 2).mean().sqrt().item()
        ss_res = (err ** 2).sum().item()
        ss_tot = ((Y_te[:, j] - Y_te[:, j].mean()) ** 2).sum().item()
        r2 = 1.0 - ss_res / ss_tot
        print(f"  {col:12s} | MAE = {mae:5.2f} um | RMSE = {rmse:5.2f} um | R2 = {r2:.4f}")

# 3. Train Baseline #1: Simple Linear Plane
linear_model = train_model(nn.Linear(2, 3), epochs=1000, lr=0.05)
evaluate("Baseline: Pure Linear (2 -> 3)", linear_model)

# 4. Train Model #2: Nonlinear PyTorch MLP Surrogate
mlp_model = nn.Sequential(
    nn.Linear(2, 32), nn.Tanh(),
    nn.Linear(32, 32), nn.Tanh(),
    nn.Linear(32, 3)
)
mlp_model = train_model(mlp_model, epochs=2000, lr=0.01)
evaluate("PyTorch MLP (2 -> 32 -> 32 -> 3)", mlp_model)

# 5. Save the trained LF surrogate + normalization stats for Lesson 3 (Multi-Fidelity)
torch.save({
    "state_dict": mlp_model.state_dict(),
    "x_mean": x_mean, "x_std": x_std,
    "y_mean": y_mean, "y_std": y_std,
}, "/home/nashid2512/cloud_slm/vaglio_mf/ml/lf_surrogate.pt")
print("\nSaved LF surrogate to ~/cloud_slm/vaglio_mf/ml/lf_surrogate.pt")
