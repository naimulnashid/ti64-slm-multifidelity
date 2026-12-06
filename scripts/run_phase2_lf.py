import csv, math, os, random, re, shutil, subprocess, time

random.seed(42)
WORK = "/home/nashid2512/cloud_slm/vaglio_mf/lf_sweep_work"
OUT_CSV = "/home/nashid2512/cloud_slm/vaglio_mf/dataset_LF.csv"

# 1. Exact Vaglio grid points inside P=[50,300], v=[500,2500], EDL<=0.30
cases = []
seen = set()
for P in [50, 100, 150, 200, 250, 300]:
    for v in [500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500]:
        if P / float(v) <= 0.300001:
            cases.append(("vaglio_grid", float(P), float(v)))
            seen.add((round(P, 2), round(v, 2)))

# 2. Stratified Latin Hypercube (45 LHS points inside P=[50,300], v=[500,2500], EDL<=0.30)
n_lhs = 45
# Generate 120 stratified candidates on feasible domain via rejection on LHS strata
valid_lhs = []
while len(valid_lhs) < n_lhs:
    # Draw small LHS batch and keep feasible
    m = 90
    p_bins = [(i + random.random()) / m for i in range(m)]
    v_bins = [(i + random.random()) / m for i in range(m)]
    random.shuffle(p_bins)
    random.shuffle(v_bins)
    for pu, vu in zip(p_bins, v_bins):
        P = round(50.0 + pu * 250.0, 2)
        v = round(500.0 + vu * 2000.0, 2)
        if P / v <= 0.30 and (P, v) not in seen:
            valid_lhs.append(("lhs_fill", P, v))
            seen.add((P, v))
            if len(valid_lhs) == n_lhs:
                break

cases.extend(valid_lhs)
print(f"Total LF runs queued: {len(cases)} (49 vaglio_grid + {len(valid_lhs)} lhs_fill)", flush=True)

def clean_times(folder):
    for name in os.listdir(folder):
        if name in ("0", "constant", "system", "dynamicCode") or name.startswith(("processor", "log")):
            continue
        try:
            if float(name) > 0:
                shutil.rmtree(os.path.join(folder, name), ignore_errors=True)
        except ValueError:
            pass
    for pdir in os.listdir(folder):
        if pdir.startswith("processor"):
            pp = os.path.join(folder, pdir)
            for name in os.listdir(pp):
                if name in ("0", "constant"):
                    continue
                try:
                    if float(name) > 0:
                        shutil.rmtree(os.path.join(pp, name), ignore_errors=True)
                except ValueError:
                    pass

fields = ["id", "source", "P_W", "v_mm_s", "EDL_J_mm", "Tmax_K",
          "W_liq_um", "D_liq_um", "L_liq_um", "W_sol_um", "D_sol_um", "Tside_K", "Tbot_K", "wall_s"]

with open(OUT_CSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    f.flush()

    for idx, (src, P, v) in enumerate(cases, 1):
        t0 = time.time()
        clean_times(WORK)
        vel = v / 1000.0
        endt = 0.00070 / vel
        dt = min(4e-6, 2.5e-6 / vel)

        for k, val in [("laserPower", P), ("laserVel", vel),
                       ("endTime", f"{endt:.6g}"), ("writeInterval", f"{endt:.6g}"),
                       ("deltaT", f"{dt:.6g}")]:
            subprocess.run(["foamDictionary", "system/controlDict", "-entry", k, "-set", str(val)],
                           cwd=WORK, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        subprocess.run("mpirun -np 16 solidFoam -parallel > log.solidFoam 2>&1", cwd=WORK, shell=True, check=True)
        subprocess.run("reconstructPar -latestTime > log.reconstruct 2>&1", cwd=WORK, shell=True, check=True)
        out = subprocess.check_output(
            ["calcSolidMelt", "-Tm", "1928.15", "-Ts", "1878.15", "-zTop", "0.0005"],
            cwd=WORK, text=True
        )
        m = re.search(
            r"MELT_RES Tmax=(\S+) W_liq=(\S+) D_liq=(\S+) L_liq=(\S+) W_sol=(\S+) D_sol=(\S+) Tside=(\S+) Tbot=(\S+)",
            out
        )
        wall = round(time.time() - t0, 2)
        row = {
            "id": idx, "source": src, "P_W": P, "v_mm_s": v, "EDL_J_mm": round(P / v, 5),
            "Tmax_K": float(m.group(1)), "W_liq_um": float(m.group(2)), "D_liq_um": float(m.group(3)),
            "L_liq_um": float(m.group(4)), "W_sol_um": float(m.group(5)), "D_sol_um": float(m.group(6)),
            "Tside_K": float(m.group(7)), "Tbot_K": float(m.group(8)), "wall_s": wall
        }
        w.writerow(row)
        f.flush()
        print(f"[{idx}/{len(cases)}] {src} P={P} v={v} -> W={row['W_liq_um']} D={row['D_liq_um']} L={row['L_liq_um']} ({wall}s)", flush=True)

print("ALL LF RUNS COMPLETE!", flush=True)
