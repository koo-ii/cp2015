"""
data_loading.py  –  Load raw txt data and build the calibrated base equilibrium.

The base calibration mirrors Steps 0-2 of RUNME_with_updated_CP.m:
  1. Load txt files and validate dimensions.
  2. Build bilateral trade matrix with domestic sales.
  3. Re-balance to zero trade surplus with two equilibrium solves.
  4. Return the state dict needed by the counterfactual analysis.
"""

import numpy as np
from pathlib import Path
from model import equilibrium_LC, compute_Fp


# ─────────────────────────────────────────────────────────────────────────────
# RAW DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_raw_data(data_dir: Path) -> dict:
    """Load all raw txt files. Returns a dict of arrays and name lists."""
    dd = data_dir

    countrynames     = Path(dd / "countrynames.txt").read_text().splitlines()
    tradeablesnames  = Path(dd / "tradeablesnames.txt").read_text().splitlines()
    nontradeablesnames = Path(dd / "nontradeablesnames.txt").read_text().splitlines()

    N          = len(countrynames)
    tradeable  = len(tradeablesnames)
    nontradeable = len(nontradeablesnames)
    J          = tradeable + nontradeable

    xbilat1993  = np.loadtxt(dd / "xbilat_base.txt")
    tau1993_raw = np.loadtxt(dd / "tariffs_base.txt")
    tau2005_raw = np.loadtxt(dd / "tariffs_after.txt")
    G           = np.loadtxt(dd / "IO.txt")
    B           = np.loadtxt(dd / "B.txt")
    GO_raw      = np.loadtxt(dd / "GO.txt")
    T_raw       = np.loadtxt(dd / "T.txt")

    # T vector: tradeable thetas from file, nontradeable = 8.22
    T_tradeable = 1.0 / T_raw                         # (tradeable,) → 1/theta
    T_nontradeable = np.full(nontradeable, 1.0 / 8.22)
    T = np.concatenate([T_tradeable, T_nontradeable])  # (J,)

    # Tariff matrices (gross, 1+t/100), non-tradeables = 1
    tau   = np.vstack([1.0 + tau1993_raw / 100.0,
                       np.ones((nontradeable * N, N))])   # (J*N, N)
    taup  = np.vstack([1.0 + tau2005_raw / 100.0,
                       np.ones((nontradeable * N, N))])   # (J*N, N)
    tau_hat = taup / tau

    # Convert bilateral trade from thousands to dollars; add non-tradeable zeros
    xbilat1993 = xbilat1993 * 1000.0
    xbilat = np.vstack([xbilat1993, np.zeros((nontradeable * N, N))])  # (J*N, N)

    return dict(
        countrynames=countrynames,
        tradeablesnames=tradeablesnames,
        nontradeablesnames=nontradeablesnames,
        N=N, J=J, tradeable=tradeable, nontradeable=nontradeable,
        xbilat_raw=xbilat,
        tau=tau, taup=taup, tau_hat=tau_hat,
        tau1993_raw=tau1993_raw, tau2005_raw=tau2005_raw,
        G=G, B=B, GO_raw=GO_raw, T=T,
    )


def _build_xbilat_full(xbilat_raw, tau, GO, B, J, N):
    """
    Given raw xbilat (J*N, N) with tariff included, compute:
     - xbilat_domestic (physical flows)
     - domestic sales
     - full xbilat (including diagonal domestic block)
    Returns (xbilat_full, xbilat_physical, GO_updated, Din, X0, Sn, VAn)
    """
    xbilat_physical = xbilat_raw / tau                  # tariff-stripped

    x = np.zeros((J, N))
    for j in range(J):
        x[j, :] = xbilat_physical[j * N:(j + 1) * N, :].sum(axis=0)

    GO_up = np.maximum(GO, x)
    domsales = GO_up - x

    aux2 = np.zeros_like(xbilat_raw)
    for j in range(J):
        aux2[j * N:(j + 1) * N, :] = np.diag(domsales[j, :])
    xbilat_full = aux2 + xbilat_raw

    xbilat_full_physical = xbilat_full / tau

    row_sums = xbilat_full.sum(axis=1)[:, None]
    Din = xbilat_full / np.where(row_sums > 0, row_sums, 1.0)

    X0 = np.zeros((J, N))
    for j in range(J):
        X0[j, :] = xbilat_full[j * N:(j + 1) * N, :].sum(axis=0)

    M = np.zeros((J, N))
    E = np.zeros((J, N))
    for j in range(J):
        blk = xbilat_full_physical[j * N:(j + 1) * N, :]
        M[j, :] = blk.sum(axis=0)
        E[j, :] = blk.sum(axis=1)
    Sn = E.sum(axis=0) - M.sum(axis=0)

    GO_jn = np.zeros((J, N))
    for j in range(J):
        GO_jn[j, :] = xbilat_full_physical[j * N:(j + 1) * N, :].sum(axis=1)

    VAjn = GO_jn * B
    VAn = VAjn.sum(axis=0)

    return xbilat_full, xbilat_full_physical, GO_up, Din, X0, Sn, VAn


# ─────────────────────────────────────────────────────────────────────────────
# ALPHA COMPUTATION
# ─────────────────────────────────────────────────────────────────────────────

def compute_alphas(X0, Fp, G, B, E, VAn, Sn, J, N):
    """Preference shares alphas (J,N) as in Step 1 of RUNME."""
    num = np.zeros((J, N))
    for n in range(N):
        irow = slice(n * J, (n + 1) * J)
        num[:, n] = X0[:, n] - G[irow, :] @ ((1.0 - B[:, n]) * E[:, n])

    denom = VAn + (X0 * (1.0 - Fp)).sum(axis=0) - Sn   # (N,)
    alphas = num / denom[None, :]

    alphas = np.clip(alphas, 0.0, None)                  # floor at 0
    col_sums = alphas.sum(axis=0)
    alphas = alphas / np.where(col_sums > 0, col_sums, 1.0)
    return alphas


# ─────────────────────────────────────────────────────────────────────────────
# FULL BASE EQUILIBRIUM BUILD  (Steps 0-2 of RUNME)
# ─────────────────────────────────────────────────────────────────────────────

def build_base_equilibrium(raw: dict, progress_cb=None, tol=1e-7) -> dict:
    """
    Runs Steps 0-2: calibrate base equilibrium, remove trade deficits.
    Returns the state dict used by run_counterfactuals().
    This is expensive (~minutes) but should be called once and cached.
    """
    N       = raw["N"]
    J       = raw["J"]
    B       = raw["B"]
    G       = raw["G"]
    T       = raw["T"]
    tau     = raw["tau"]
    taup    = raw["taup"]
    tau_hat = raw["tau_hat"]
    GO_raw  = raw["GO_raw"]

    if progress_cb:
        progress_cb("Step 1/4: Building bilateral trade matrix…", 5)

    # ── Step 1: Base equilibrium with observed trade deficits ────────────────
    # xbilat_raw includes tariff wedge (xbilat1993*tau for tradeables)
    xbilat_with_tau = raw["xbilat_raw"] * tau   # (J*N, N) - replicates MATLAB line 246

    (xbilat_full, xbilat_phys, GO1,
     Din1, X0_1, Sn_1, VAn_1) = _build_xbilat_full(xbilat_with_tau, tau, GO_raw, B, J, N)

    Fp_1 = compute_Fp(Din1, tau, J, N)

    alphas = compute_alphas(X0_1, Fp_1, G, B,
                            np.array([xbilat_phys[j * N:(j + 1) * N, :].sum(axis=1)
                                      for j in range(J)]),
                            VAn_1, Sn_1, J, N)

    if progress_cb:
        progress_cb("Step 2/4: First equilibrium solve (removing trade deficits)…", 20)

    # ── Step 2A: First solver pass ────────────────────────────────────────────
    wf0_a, pf0_a, PQ_a, Fp_a, Dinp_a, _, Snp_a, _ = equilibrium_LC(
        tau_hat, taup, alphas, T, B, G, Din1, J, N,
        VAn_1 / 100_000, Sn_1 / 100_000,
        vfactor=-0.2, tol=tol, progress_cb=None
    )

    PQ_vec_a = PQ_a.ravel(order='C')[:, None]
    Dinp_om_a = Dinp_a / taup
    xbilattau_a = PQ_vec_a * Dinp_om_a                 # (J*N, N)
    xbilatp_a = xbilattau_a * taup

    # Remove diagonal (domestic)
    for j in range(J):
        for n in range(N):
            xbilatp_a[n + j * N, n] = 0.0

    if progress_cb:
        progress_cb("Step 3/4: Rebuilding base with zero trade surplus…", 50)

    # ── Step 2B: Rebuild Din with zero surplus ────────────────────────────────
    (xbilat_b, xbilat_phys_b, GO2,
     Din2, X0_2, Sn_2, VAn_2) = _build_xbilat_full(xbilatp_a, tau, GO_raw, B, J, N)

    Sn_2 = Sn_2 * 0.0                                   # force zero surplus

    wf0_b, pf0_b, PQ_b, Fp_b, Dinp_b, _, _, _ = equilibrium_LC(
        tau_hat, taup, alphas, T, B, G, Din2, J, N,
        VAn_2 / 100_000, Sn_2 / 100_000,
        vfactor=-0.2, tol=tol, progress_cb=None
    )

    PQ_vec_b = PQ_b.ravel(order='C')[:, None]
    Dinp_om_b = Dinp_b / taup
    xbilattau_b = PQ_vec_b * Dinp_om_b
    xbilatp_b = xbilattau_b * taup
    for j in range(J):
        for n in range(N):
            xbilatp_b[n + j * N, n] = 0.0

    if progress_cb:
        progress_cb("Step 4/4: Final base equilibrium…", 75)

    # ── Step 2C: Build final Din (the "initial_condition_base_noS" state) ─────
    (xbilat_c, xbilat_phys_c, GO3,
     Din3, X0_3, Sn_3, VAn_3) = _build_xbilat_full(xbilatp_b, tau, GO2, B, J, N)

    Sn_3 = Sn_3 * 0.0

    _, _, _, Fp_3, _, _, _, _ = equilibrium_LC(
        tau_hat, taup, alphas, T, B, G, Din3, J, N,
        VAn_3 / 100_000, Sn_3 / 100_000,
        vfactor=-0.2, tol=tol, progress_cb=None
    )

    Fp_3_final = compute_Fp(Din3, tau, J, N)
    In = VAn_3 + (X0_3 * (1.0 - Fp_3_final)).sum(axis=0) - Sn_3

    if progress_cb:
        progress_cb("Base equilibrium ready.", 100)

    return dict(
        alphas=alphas, T=T, B=B, G=G,
        Din=Din3, J=J, N=N,
        VAn=VAn_3, Sn=Sn_3,
        X0=X0_3, F=Fp_3_final,
        xbilattau=xbilat_phys_c,
        tau=tau, In=In,
        countrynames=raw["countrynames"],
        tradeablesnames=raw["tradeablesnames"],
        nontradeablesnames=raw["nontradeablesnames"],
        tradeable=raw["tradeable"],
        nontradeable=raw["nontradeable"],
    )
