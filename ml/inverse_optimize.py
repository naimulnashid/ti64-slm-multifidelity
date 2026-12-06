"""
Inverse Process Optimization for Ti-6Al-4V SLM using the saved PyTorch Multi-Fidelity Surrogate.

Combines:
  Method A: Dense 201x201 vectorized robust constrained search (D - 2*std >= D_min, D/W <= AR_max)
  Method B: Differentiable PyTorch Autograd optimization directly over (P, v)
  Output:   Top recipes + fig4_pareto_inverse.png
"""

import argparse
import math
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(4)
HERE = os.path.dirname(os.path.abspath(__file__))


def feats_tensor(P: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Differentiable [P, v, P/v, P/sqrt(v)] feature builder."""
    return torch.stack([P, v, P / v, P / torch.sqrt(v)], dim=-1)


class ExactARDGP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.log_ell = nn.Parameter(torch.zeros(d, dtype=torch.float64))
        self.log_sf = nn.Parameter(torch.zeros(1, dtype=torch.float64))
        self.log_sn = nn.Parameter(torch.tensor([-2.5], dtype=torch.float64))

    def kernel(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        ell = self.log_ell.exp().clamp(min=0.05, max=20.0)
        diff = (A[:, None, :] - B[None, :, :]) / ell
        return self.log_sf.exp() * torch.exp(-0.5 * (diff ** 2).sum(dim=-1))

    def fit(self, Xtr: torch.Tensor, ytr: torch.Tensor, steps: int = 400):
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

    def forward_predict(self, Xtr: torch.Tensor, ytr: torch.Tensor, Xte: torch.Tensor):
        """Differentiable GP posterior mean & std (supports autograd w.r.t. Xte!)."""
        K = self.kernel(Xtr, Xtr) + (self.log_sn.exp() + 1e-4) * torch.eye(len(Xtr), dtype=torch.float64)
        L = torch.linalg.cholesky(K)
        K_s = self.kernel(Xtr, Xte)
        K_ss = self.log_sf.exp().expand(len(Xte)) + self.log_sn.exp()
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

    def forward(self, x_n: torch.Tensor, ylf_n: torch.Tensor) -> torch.Tensor:
        return self.alpha * ylf_n + self.bias + self.res(torch.cat([x_n, ylf_n], dim=-1))


class SurrogateEngine:
    def __init__(self, bundle_path: str):
        B = torch.load(bundle_path, map_location="cpu", weights_only=False)
        self.X_hf = B["X_hf"]
        self.Y_hf = B["Y_hf"]
        self.hf_xm, self.hf_xs = B["hf_xm"], B["hf_xs"]
        self.ym3, self.ys3 = B["ym3"], B["ys3"]
        self.lfx_m, self.lfx_s = B["lfx_m"], B["lfx_s"]
        self.lfy_m, self.lfy_s = B["lfy_m"], B["lfy_s"]
        self.X_hf_n = (self.X_hf - self.hf_xm) / self.hf_xs

        self.lf_models = []
        for sd in B["lf_ens"]:
            m = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 3))
            m.load_state_dict(sd)
            for p in m.parameters(): p.requires_grad_(False)
            m.eval()
            self.lf_models.append(m)

        self.mfnn_models = []
        for sd in B["mfnn_ens"]:
            m = MFNN()
            m.load_state_dict(sd)
            for p in m.parameters(): p.requires_grad_(False)
            m.eval()
            self.mfnn_models.append(m)

        self.res_gps = []
        for item in B["res_gps"]:
            gp = ExactARDGP(4)
            gp.load_state_dict(item["state_dict"])
            for p in gp.parameters(): p.requires_grad_(False)
            gp.eval()
            self.res_gps.append((gp, item["tm"], item["ts"], item["y_norm"]))

        # Fit champion HF-only ARD GPs for W, D, L
        self.hf_gps = []
        for j in range(3):
            ym, ys = self.Y_hf[:, j].mean(), self.Y_hf[:, j].std().clamp(min=1e-8)
            gp = ExactARDGP(4)
            gp.fit(self.X_hf_n, (self.Y_hf[:, j] - ym) / ys, steps=400)
            for p in gp.parameters(): p.requires_grad_(False)
            gp.eval()
            self.hf_gps.append((gp, ym, ys, (self.Y_hf[:, j] - ym) / ys))

    def predict_diff(self, P: torch.Tensor, v: torch.Tensor):
        """Differentiable forward pass for any batch of (P, v) tensors."""
        X_raw = feats_tensor(P, v)
        Xn = (X_raw - self.hf_xm) / self.hf_xs
        Xn_lf = (X_raw.float() - self.lfx_m) / self.lfx_s
        Y_lf = torch.stack([m(Xn_lf) * self.lfy_s + self.lfy_m for m in self.lf_models], dim=0).mean(dim=0).double()

        Ylf_n = (Y_lf - self.ym3) / self.ys3
        Y_mfnn = torch.stack([m(Xn.float(), Ylf_n.float()).double() * self.ys3 + self.ys3 * 0.0 + self.ym3 for m in self.mfnn_models], dim=0).mean(dim=0)

        # W (HF-GP), L (HF-GP)
        W_mu, W_sd = self.hf_gps[0][0].forward_predict(self.X_hf_n, self.hf_gps[0][3], Xn)
        W_pred = W_mu * self.hf_gps[0][2] + self.hf_gps[0][1]
        W_std = W_sd * self.hf_gps[0][2]

        L_mu, _ = self.hf_gps[2][0].forward_predict(self.X_hf_n, self.hf_gps[2][3], Xn)
        L_pred = L_mu * self.hf_gps[2][2] + self.hf_gps[2][1]

        # D (Hybrid: 50% MFNN + 50% ResGP, uncertainty from ResGP)
        D_res_mu, D_res_sd = self.res_gps[1][0].forward_predict(self.X_hf_n, self.res_gps[1][3], Xn)
        D_resgp = Y_lf[:, 1] + (D_res_mu * self.res_gps[1][2] + self.res_gps[1][1])
        D_pred = 0.5 * Y_mfnn[:, 1] + 0.5 * D_resgp
        D_std = D_res_sd * self.res_gps[1][2]

        return W_pred, D_pred, L_pred, W_std, D_std


def main():
    ap = argparse.ArgumentParser(description="Inverse SLM Process Optimizer (PyTorch Multi-Fidelity)")
    ap.add_argument("--d-min", type=float, default=45.0, help="Min robust depth (D - 2*std) [um] to avoid LoF (default 45)")
    ap.add_argument("--d-max", type=float, default=140.0, help="Max depth [um] (default 140)")
    ap.add_argument("--w-min", type=float, default=95.0, help="Min width W [um] for good overlap (default 95)")
    ap.add_argument("--ar-max", type=float, default=0.80, help="Max aspect ratio D/W to avoid keyhole porosity (default 0.80)")
    ap.add_argument("--sd-max", type=float, default=6.0, help="Max allowed GP std(D) [um] (default 6.0)")
    ap.add_argument("--target-d", type=float, default=65.0, help="Exact target depth D [um] for Autograd solver (default 65)")
    args = ap.parse_args()

    bundle = os.path.join(HERE, "mf_surrogate_bundle.pt")
    eng = SurrogateEngine(bundle)

    # --- METHOD A: Dense 201x201 Vectorized Constrained Grid Search ---
    Pg = torch.linspace(50.0, 300.0, 201, dtype=torch.float64)
    vg = torch.linspace(500.0, 2500.0, 201, dtype=torch.float64)
    PP, VV = torch.meshgrid(Pg, vg, indexing="ij")
    P_flat, v_flat = PP.reshape(-1), VV.reshape(-1)
    edl = P_flat / v_flat

    with torch.no_grad():
        W, D, L, Wsd, Dsd = eng.predict_diff(P_flat, v_flat)

    D_rob = D - 2.0 * Dsd
    AR = D / W.clamp(min=1.0)
    feasible = (edl <= 0.30001) & (D_rob >= args.d_min) & (D <= args.d_max) & (W >= args.w_min) & (AR <= args.ar_max) & (Dsd <= args.sd_max)

    print("\n================ METHOD A: ROBUST VECTORIZED GRID SEARCH ================")
    print(f"Constraints: D - 2*std >= {args.d_min} um | D <= {args.d_max} um | W >= {args.w_min} um | D/W <= {args.ar_max} | std(D) <= {args.sd_max} um")
    print(f"Feasible points found: {int(feasible.sum())} / {int((edl <= 0.30001).sum())} inside EDL <= 0.30 J/mm")

    if feasible.any():
        idx_f = torch.where(feasible)[0]
        # Top fastest speed
        order_v = idx_f[torch.argsort(v_flat[idx_f], descending=True)]
        # Top area build rate (v * W)
        rate = v_flat * W
        order_r = idx_f[torch.argsort(rate[idx_f], descending=True)]

        print("\nTop 5 Fastest Scan Speed Recipes (Max v):")
        for k in order_v[:5]:
            print(f"  P={P_flat[k]:6.1f} W, v={v_flat[k]:6.0f} mm/s (EDL={edl[k]:.3f}) -> "
                  f"W={W[k]:5.1f} um, D={D[k]:5.1f} +- {2*Dsd[k]:4.1f} um, L={L[k]:5.1f} um, D/W={AR[k]:.2f}")

        best = order_r[0]
        print(f"\nHighest Area Build-Rate Recipe (Max v * W): P={P_flat[best]:.1f} W, v={v_flat[best]:.0f} mm/s "
              f"(W={W[best]:.1f}, D={D[best]:.1f}, D/W={AR[best]:.2f})")
    else:
        print("No points satisfied all constraints — try relaxing --d-min or --ar-max.")

    # --- METHOD B: Differentiable PyTorch Autograd Target Optimization ---
    # Parameterize P in [50, 300], v in [500, 2500] via sigmoid so bounds hold smoothly
    uP = nn.Parameter(torch.tensor([0.8], dtype=torch.float64))
    uv = nn.Parameter(torch.tensor([0.8], dtype=torch.float64))
    opt = torch.optim.Adam([uP, uv], lr=0.04)

    for _ in range(300):
        opt.zero_grad()
        P_c = 50.0 + 250.0 * torch.sigmoid(uP)
        v_c = 500.0 + 2000.0 * torch.sigmoid(uv)
        Wc, Dc, Lc, _, Dsdc = eng.predict_diff(P_c, v_c)
        ar_c = Dc / Wc.clamp(min=1.0)
        edl_c = P_c / v_c

        loss = (
            ((Dc - args.target_d) / 10.0) ** 2
            + 20.0 * torch.relu(ar_c - args.ar_max) ** 2
            + 50.0 * torch.relu(edl_c - 0.30) ** 2
            + 10.0 * torch.relu(args.w_min - Wc) ** 2
            - 0.15 * (v_c / 2500.0)   # push toward fastest scan speed!
        )
        loss.backward()
        opt.step()

    with torch.no_grad():
        P_opt = 50.0 + 250.0 * torch.sigmoid(uP)
        v_opt = 500.0 + 2000.0 * torch.sigmoid(uv)
        W_opt, D_opt, L_opt, _, Dsd_opt = eng.predict_diff(P_opt, v_opt)

    print(f"\n================ METHOD B: PYTORCH AUTOGRAD TARGET SOLVER (Target D = {args.target_d} um) ================")
    print(f"  Optimal Continuous Recipe: P* = {P_opt.item():.2f} W, v* = {v_opt.item():.1f} mm/s (EDL = {(P_opt/v_opt).item():.3f} J/mm)")
    print(f"  Predicted Melt Pool:       W = {W_opt.item():.1f} um, D = {D_opt.item():.1f} +- {2*Dsd_opt.item():.1f} um, "
          f"L = {L_opt.item():.1f} um, D/W = {(D_opt/W_opt).item():.2f}")

    # --- Plot fig4_pareto_inverse.png ---
    edl_np = edl.numpy().reshape(PP.shape)
    W_np = np.where(edl_np <= 0.30, W.numpy().reshape(PP.shape), np.nan)
    D_np = np.where(edl_np <= 0.30, D.numpy().reshape(PP.shape), np.nan)
    Drob_np = np.where(edl_np <= 0.30, D_rob.numpy().reshape(PP.shape), np.nan)
    AR_np = np.where(edl_np <= 0.30, AR.numpy().reshape(PP.shape), np.nan)
    feas_np = feasible.numpy().reshape(PP.shape)
    PP_np, VV_np = PP.numpy(), VV.numpy()

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=180)

    # Left: Safe Operating Window on P-v Map
    ax = axes[0]
    cf = ax.contourf(VV_np, PP_np, D_np, levels=18, cmap="viridis", alpha=0.9)
    plt.colorbar(cf, ax=ax, label="Predicted Depth D [um]")
    ax.contourf(VV_np, PP_np, feas_np.astype(float), levels=[0.5, 1.5], colors=["none"], hatches=["///"], alpha=0.0)
    ax.contour(VV_np, PP_np, feas_np.astype(float), levels=[0.5], colors=["lime"], linewidths=2.0)
    ax.contour(VV_np, PP_np, Drob_np, levels=[args.d_min], colors=["white"], linestyles="--", linewidths=1.5)
    ax.contour(VV_np, PP_np, AR_np, levels=[args.ar_max], colors=["cyan"], linestyles="-", linewidths=1.5)
    v_line = np.linspace(500, 1000, 50)
    ax.plot(v_line, 0.30 * v_line, "r--", lw=1.4, label="EDL = 0.30 J/mm")
    ax.scatter([v_opt.item()], [P_opt.item()], marker="*", s=240, c="gold", edgecolor="k", zorder=6,
               label=f"Autograd P*={P_opt.item():.0f}W, v*={v_opt.item():.0f}mm/s")
    ax.set_xlabel("Scan Speed v [mm/s]")
    ax.set_ylabel("Laser Power P [W]")
    ax.set_title(f"Safe Conduction Window (Green Outline)\nLoF: D-2s>={args.d_min:.0f}um (white) | Keyhole: D/W<={args.ar_max:.2f} (cyan)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.2)

    # Right: Speed vs Robust Depth Pareto Scatter
    ax2 = axes[1]
    m_in = (edl <= 0.30).numpy()
    sc = ax2.scatter(v_flat.numpy()[m_in], D_rob.numpy()[m_in], c=AR.numpy()[m_in], cmap="coolwarm",
                     s=6, alpha=0.35, vmin=0.1, vmax=1.2)
    plt.colorbar(sc, ax=ax2, label="Aspect Ratio D / W")
    if feasible.any():
        ax2.scatter(v_flat.numpy()[feasible.numpy()], D_rob.numpy()[feasible.numpy()],
                    c="lime", s=8, alpha=0.55, label="Feasible Safe Window")
    ax2.axhline(args.d_min, color="k", ls="--", lw=1.2, label=f"Min Robust Depth = {args.d_min:.0f} um")
    ax2.scatter([v_opt.item()], [(D_opt - 2*Dsd_opt).item()], marker="*", s=240, c="gold", edgecolor="k", zorder=6,
                label=f"Target D={args.target_d:.0f}um Optimum")
    ax2.set_xlabel("Scan Speed v [mm/s] (Productivity ->)")
    ax2.set_ylabel("Robust Depth (D - 2*std) [um]")
    ax2.set_title("Productivity vs. Robust Penetration Depth")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    out_png = os.path.join(os.path.dirname(HERE), "figures", "fig4_pareto_inverse.png")
    plt.savefig(out_png)
    print(f"\nSaved Pareto chart to: {out_png}")


if __name__ == "__main__":
    main()
