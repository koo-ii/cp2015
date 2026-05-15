"""
precompute_fast.py
==================
Fast version: patches equilibrium_LC to use a low maxit cap so it finishes
quickly. Produces a rough cache; re-run precompute_base.py for full precision.
"""

import numpy as np
from pathlib import Path
import time
import sys

DATA_DIR = Path(__file__).parent / "data"
OUT_FILE = DATA_DIR / "base_equilibrium.npz"

sys.path.insert(0, str(Path(__file__).parent))

# --- Monkey-patch equilibrium_LC to cap iterations ---
import model as _model

_original_eq = _model.equilibrium_LC

def _fast_eq(*args, **kwargs):
    kwargs.setdefault('maxit', 150)
    kwargs.setdefault('tol', 1e-3)
    return _original_eq(*args, **kwargs)

_model.equilibrium_LC = _fast_eq

# Also patch PH inner loop
_original_PH = _model.PH
def _fast_PH(*args, **kwargs):
    kwargs['tol'] = 1e-3
    kwargs['maxit'] = 100
    return _original_PH(*args, **kwargs)
_model.PH = _fast_PH

import data_loading as _dl
_dl.equilibrium_LC = _fast_eq  # patch the imported reference too

from data_loading import load_raw_data, build_base_equilibrium


def main():
    print("Loading raw data...", flush=True)
    raw = load_raw_data(DATA_DIR)
    print(f"  N={raw['N']} countries, J={raw['J']} sectors "
          f"({raw['tradeable']} tradeable + {raw['nontradeable']} non-tradeable)")

    def progress(msg, pct):
        bar = "=" * (pct // 5) + "-" * (20 - pct // 5)
        print(f"  [{bar}] {pct:3d}%  {msg}", flush=True)

    print("\nBuilding base equilibrium (fast mode: maxit=150, tol=1e-3)...")
    t0 = time.time()
    base = build_base_equilibrium(raw, progress_cb=progress, tol=1e-3)
    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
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
