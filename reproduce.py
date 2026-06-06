"""
reproduce.py — ONE COMMAND to regenerate the whole paper's evidence.

    python reproduce.py            # run all gates + regenerate figures
    python reproduce.py --figs     # only regenerate figures
    python reproduce.py --gates    # only run the gate scripts

Runs every E* experiment at its fixed seed, captures the verdict line, writes
results/<exp>.txt, regenerates figures/, and prints a PASS/FAIL gate table.
"""
import os
import re
import sys
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

GATES = [
    ("E0  localized phase exists", "run_e0.py"),
    ("E1  d=1 closed forms", "run_e1.py"),
    ("E2  credibility (Barooah/Sinopoli/Maxwell)", "run_e2.py"),
    ("E4  control + design rules", "run_e4.py"),
    ("E5  robustness (disorder/heterogeneity/mobility)", "run_e5.py"),
    ("E6  quenched-network rigidity", "run_e6.py"),
    ("E7  divergence = precision-floor scaling (audit)", "run_e7.py"),
    ("E8  physical floor Theta(1/A) + Kesten tail index", "run_e8.py"),
    ("E9  mean-field collapse validity + bearing isostatic", "run_e9.py"),
    ("E10 deep-cascade validity (multiplicative vs resistance)", "run_e10.py"),
    ("E11 isostatic degree: bracket + continuous crossing", "run_e11.py"),
    ("E12 Theta(1/A) reconciled with eps (multi-decade)", "run_e12.py"),
]
VERDICT = re.compile(r"(GATE:\s*(PASS|FAIL)|E\d:\s*(PASS|FAIL))", re.I)


def run_gates():
    rows = []
    for label, script in GATES:
        print(f"  running {script} ...", flush=True)
        p = subprocess.run([sys.executable, script], cwd=HERE,
                           capture_output=True, text=True)
        out = p.stdout
        with open(os.path.join(RESULTS, script.replace(".py", ".txt")), "w") as f:
            f.write(out)
        verds = VERDICT.findall(out)
        status = "PASS" if (verds and all("FAIL" not in v[0].upper() for v in verds)) else \
                 ("PASS" if "PASS" in out and "FAIL" not in out.split("VERDICT")[-1] else "?")
        # robust: look at the last verdict token
        toks = re.findall(r"\b(PASS|FAIL)\b", out)
        status = toks[-1] if toks else ("OK" if p.returncode == 0 else "ERR")
        rows.append((label, status))
    return rows


def main():
    only_figs = "--figs" in sys.argv
    only_gates = "--gates" in sys.argv
    rows = []
    if not only_figs:
        print("=" * 70 + "\nRUNNING GATES\n" + "=" * 70)
        rows = run_gates()
    if not only_gates:
        print("=" * 70 + "\nGENERATING FIGURES\n" + "=" * 70)
        import figures
        figures.generate_all()
    if rows:
        print("\n" + "=" * 70 + "\nGATE SUMMARY\n" + "=" * 70)
        for label, status in rows:
            print(f"  [{status:>4}]  {label}")
        allpass = all(s == "PASS" for _, s in rows)
        print("-" * 70)
        print(f"  {'ALL GATES PASS' if allpass else 'some gates need attention'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
