"""
precompute_base.py
==================
Run this ONCE before launching the Streamlit app:

    python precompute_base.py

It builds the calibrated base equilibrium from the raw data files and saves
the result to data/base_equilibrium.npz.  The app then loads that file
instantly on every start — no recomputation needed.

Re-run this script only if you replace the underlying data files.
"""

import numpy as np
from pathlib import Path
import time
import sys

DATA_DIR = Path(__file__).parent / "data"
OUT_FILE = DATA_DIR / "base_equilibrium.npz"

sys.path.insert(0, str(Path(__file__).parent))
from data_loading import load_raw_data, build_base_equilibrium


def main():
    print("Loading raw data...", flush=True)
    raw = load_raw_data(DATA_DIR)
    print(f"  N={raw['N']} countries, J={raw['J']} sectors "
          f"({raw['tradeable']} tradeable + {raw['nontradeable']} non-tradeable)")

    def progress(msg, pct):
        bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
        print(f"  [{bar}] {pct:3d}%  {msg}", flush=True)

    print("\nBuilding base equilibrium (this takes ~60 seconds)...")
    t0 = time.time()
    base = build_base_equilibrium(raw, progress_cb=progress, tol=1e-6)
    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s")

    # Save all arrays to npz
    print(f"\nSaving to {OUT_FILE} ...", flush=True)
    np.savez_compressed(
        OUT_FILE,
        alphas=base["alphas"],
        T=base["T"],
        B=base["B"],
        G=base["G"],
        Din=base["Din"],
        VAn=base["VAn"],
        Sn=base["Sn"],
        X0=base["X0"],
        F=base["F"],
        xbilattau=base["xbilattau"],
        tau=base["tau"],
        In=base["In"],
        # scalars stored as 0-d arrays
        J=np.array(base["J"]),
        N=np.array(base["N"]),
        tradeable=np.array(base["tradeable"]),
        nontradeable=np.array(base["nontradeable"]),
    )
    size_kb = OUT_FILE.stat().st_size / 1024
    print(f"Saved ({size_kb:.0f} KB)")
    print("\nYou can now run:  streamlit run app.py")


if __name__ == "__main__":
    main()
