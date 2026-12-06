import csv, os, re, shutil, subprocess, time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_ROOT = os.environ.get("SLM_HF_WORK_ROOT", os.path.join(REPO_ROOT, "openfoam_runs"))
BASE = os.path.join(REPO_ROOT, "openfoam", "hf_template")
OUT_CSV = os.path.join(REPO_ROOT, "data", "dataset_HF.csv")

fields = ["name", "source", "P_W", "v_mm_s", "EDL_J_mm",
          "W_Tm_um", "D_Tm_um", "L_Tm_um", "W_Ts_um", "D_Ts_um", "H_bead_um",
          "Peak_Vol_um3", "Cumul_Vol_um3", "Peak_T_K", "Tside_K", "Tbot_K", "wall_s"]

def parse_calc(txt, name, src, P, v, wall):
    def g(pat):
        m = re.search(pat, txt)
        return float(m.group(1)) if m else float("nan")
    return {
        "name": name, "source": src, "P_W": P, "v_mm_s": v, "EDL_J_mm": round(P / v, 5),
        "W_Tm_um": g(r"W \(T>=Tm\) \[um\]\s*:\s*([0-9.eE+-]+)"),
        "D_Tm_um": g(r"D \(T>=Tm\) \[um\]\s*:\s*([0-9.eE+-]+)"),
        "L_Tm_um": g(r"L \(T>=Tm\) \[um\]\s*:\s*([0-9.eE+-]+)"),
        "W_Ts_um": g(r"W \(T>=Ts\) \[um\]\s*:\s*([0-9.eE+-]+)"),
        "D_Ts_um": g(r"D \(T>=Ts\) \[um\]\s*:\s*([0-9.eE+-]+)"),
        "H_bead_um": g(r"H_bead\s*\[um\]\s*:\s*([0-9.eE+-]+)"),
        "Peak_Vol_um3": g(r"Peak / Cumul Vol\s*:\s*([0-9.eE+-]+)"),
        "Cumul_Vol_um3": g(r"Peak / Cumul Vol\s*:\s*[0-9.eE+-]+\s*/\s*([0-9.eE+-]+)"),
        "Peak_T_K": g(r"Peak T / Tside / Tbot\s*:\s*([0-9.eE+-]+)"),
        "Tside_K": g(r"Peak T / Tside / Tbot\s*:\s*[0-9.eE+-]+\s*/\s*([0-9.eE+-]+)"),
        "Tbot_K": g(r"Peak T / Tside / Tbot\s*:\s*[0-9.eE+-]+\s*/\s*[0-9.eE+-]+\s*/\s*([0-9.eE+-]+)"),
        "wall_s": wall
    }

rows = []
anchors = [
    ("lbf_anchor_P100_V1000", "anchor", 100.0, 1000.0, 2395.0),
    ("lbf_anchor_P150_V1000", "anchor", 150.0, 1000.0, 2520.0),
    ("lbf_anchor_P150_V500",  "anchor", 150.0, 500.0,  7300.0),
]
for name, src, P, v, wall in anchors:
    txt = open(f"{RUN_ROOT}/{name}/log.calc").read()
    rows.append(parse_calc(txt, name, src, P, v, wall))

with open(OUT_CSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for r in rows:
        w.writerow(r)
    f.flush()

queue = [
    (300, 2500),
    (100, 2000),
    (250, 2000),
    (200, 1500),
    (250, 1250),
    (300, 1000),
    (200, 750),
    (50,  500),
]

for idx, (P, v) in enumerate(queue, 1):
    name = f"lbf_hf_P{P}_V{v}"
    case = f"{RUN_ROOT}/{name}"
    if os.path.exists(f"{case}/log.calc"):
        print(f"[{idx}/8] Skipping existing {name}", flush=True)
        continue
    t0 = time.time()
    print(f"[{idx}/8] Launching {name} (P={P}W, v={v}mm/s)...", flush=True)
    shutil.rmtree(case, ignore_errors=True)
    shutil.copytree(BASE, case)

    vel = v / 1000.0
    endt = 0.00028 / vel
    wint = endt / 7.0

    open(f"{case}/constant/timeVsLaserPosition", "w").write(
        f"(\n    (0.0        (0.00010 0.000270 0.000435))\n    ({endt:.8g} (0.00038 0.000270 0.000435))\n)\n"
    )
    open(f"{case}/constant/timeVsLaserPower", "w").write(
        f"(\n    (0.0        {P})\n    ({endt:.8g} {P})\n)\n"
    )
    subprocess.run(["foamDictionary", "system/controlDict", "-entry", "endTime", "-set", f"{endt:.8g}"],
                   cwd=case, stdout=subprocess.DEVNULL, check=True)
    subprocess.run(["foamDictionary", "system/controlDict", "-entry", "writeInterval", "-set", f"{wint:.8g}"],
                   cwd=case, stdout=subprocess.DEVNULL, check=True)

    subprocess.run("mpirun -np 16 laserbeamFoam -parallel > log.lbf 2>&1", cwd=case, shell=True, check=True)
    subprocess.run("reconstructPar -newTimes > log.reconstruct 2>&1", cwd=case, shell=True, check=True)
    subprocess.run(
        "calcVaglioLBF -Tm 1933 -Ts 1878 -zSub 320e-6 -yCen 270e-6 -xMin 180e-6 -xMax 340e-6 > log.calc 2>&1",
        cwd=case, shell=True, check=True
    )
    for pdir in os.listdir(case):
        if pdir.startswith("processor"):
            shutil.rmtree(f"{case}/{pdir}", ignore_errors=True)

    wall = round(time.time() - t0, 1)
    txt = open(f"{case}/log.calc").read()
    r = parse_calc(txt, name, "space_fill", float(P), float(v), wall)
    with open(OUT_CSV, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=fields).writerow(r)
    print(f"  -> DONE {name}: W={r['W_Tm_um']} D={r['D_Tm_um']} L={r['L_Tm_um']} H={r['H_bead_um']} Tbot={r['Tbot_K']} ({wall}s)", flush=True)

print("ALL 8 HF RUNS COMPLETE!", flush=True)
