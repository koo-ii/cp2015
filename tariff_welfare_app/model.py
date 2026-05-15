"""
model.py  –  Core Caliendo-Parro (2015) model functions
All indexing follows the MATLAB convention mapped to 0-based Python:
  Din[(j*N)+n, i]  =  lambda_{n,i}^j   (importer n, exporter i, sector j)
  T[j]             =  1/theta_j         (after inversion in data_loading)
"""

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def build_LT(T, J, N):
    """(J*N,) vector where block j gets value T[j] = 1/theta_j."""
    LT = np.empty(J * N)
    for j in range(J):
        LT[j * N:(j + 1) * N] = T[j]
    return LT


# ─────────────────────────────────────────────────────────────────────────────
# PRICE INDEX (inner convergence)
# ─────────────────────────────────────────────────────────────────────────────

def PH(wf0, tau_hat, T, B, G, Din, J, N, tol=1e-7, maxit=2000):
    """
    Solve for sectoral price change factors pf0 (J×N) and unit costs c (J×N)
    given wage changes wf0 (N,).  Hat-algebra: initialised at 1.
    G is (N*J, J): block i = G[i*J:(i+1)*J, :] is the J×J IO matrix for country i.
    """
    LT = build_LT(T, J, N)              # (J*N,)
    LT_mat = np.tile(LT[:, None], (1, N))  # (J*N, N)

    # Pre-stack G blocks into a (N, J, J) tensor for vectorised lc computation
    # G[i*J:(i+1)*J, :] is (J,J); we need G_i.T @ lp[:,i] for each i
    G_stack = G.reshape(N, J, J)         # (N, J, J)  — G[i*J:(i+1)*J, :]

    pf0 = np.ones((J, N))
    c = np.ones((J, N))   # fallback if loop never runs
    pfmax = 1.0
    it = 0

    # Pre-compute tau_hat adjusted shares (constant inside the while loop)
    Din_om = Din * (tau_hat ** (-1.0 / LT_mat))  # (J*N, N)

    while it < maxit and pfmax > tol:
        lw = np.log(np.maximum(wf0, 1e-300))
        lp = np.log(np.maximum(pf0, 1e-300))

        # Log unit costs  lc[j,i] = B[j,i]*lw[i] + (1-B[j,i]) * (G_i.T @ lp[:,i])[j]
        # Vectorised: G_stack is (N,J,J); lp is (J,N)
        # G_i.T @ lp[:,i]  =>  einsum('ijk,ki->ji', G_stack, lp) but shaped (N,J)
        # G_stack[i,k,j] * lp[k,i] summed over k → result[i,j]
        # G_i is G_stack[i,:,:] shape (J,J); G_i.T is (J,J); G_i.T @ lp[:,i] sums over row k of G_i.T
        # G_i.T[j,k] = G_stack[i,k,j]; result[i,j] = sum_k G_stack[i,k,j]*lp[k,i]
        Gtp = np.einsum('ikj,ki->ij', G_stack, lp)  # (N, J): G_i.T @ lp[:,i] for each i
        lc = B * lw[None, :] + (1.0 - B) * Gtp.T   # (J, N)
        c = np.exp(lc)                               # (J, N)

        # Price index update (vectorised over j and n simultaneously)
        # For sector j, importer n: phat[j,n] = (Din_om[n+j*N,:] @ c[j,:]^{-theta_j})^{-T[j]}
        # Reshape Din_om to (J, N, N): axis0=sector, axis1=importer, axis2=exporter
        Din_om_3d = Din_om.reshape(J, N, N)          # Din_om[j*N:(j+1)*N, :] => (J,N,N)

        # c_pow[j, i] = c[j,i]^{-1/T[j]}  (exporter axis)
        theta = (1.0 / T)                            # (J,) = theta_j
        c_pow = c ** (-theta[:, None])               # (J, N) exporter dimension

        # val[j, n] = sum_i Din_om_3d[j,n,i] * c_pow[j,i]
        val = np.einsum('jni,ji->jn', Din_om_3d, c_pow)  # (J, N)

        phat = np.where(val > 0, val ** (-T[:, None]), 1.0)  # (J, N)

        pfdev = np.abs(phat - pf0)
        pf0 = phat
        pfmax = pfdev.max()
        it += 1

    return pf0, c


# ─────────────────────────────────────────────────────────────────────────────
# TRADE SHARES UPDATE
# ─────────────────────────────────────────────────────────────────────────────

def Dinprime(Din, tau_hat, c, T, J, N):
    """Updated trade shares Dinp (J*N, N) given cost changes c (J,N)."""
    LT = build_LT(T, J, N)
    LT_mat = np.tile(LT[:, None], (1, N))

    # cp[j,i] = c[j,i]^{-theta_j}
    cp = np.empty((J, N))
    for j in range(J):
        cp[j, :] = c[j, :] ** (-1.0 / T[j])

    Din_om = Din * (tau_hat ** (-1.0 / LT_mat))    # (J*N, N)

    # DD[n+j*N, i] = Din_om[n+j*N,i] * cp[j,i]
    DD = np.zeros((J * N, N))
    for n in range(N):
        idx = np.arange(n, J * N, N)               # rows for importer n
        DD[idx, :] = Din_om[idx, :] * cp           # (J, N) × (J, N)

    # Price index denominator for each (importer,sector) cell
    row_sums = DD.sum(axis=1)                       # (J*N,)
    phat_flat = np.where(row_sums > 0, row_sums ** (-LT), 1.0)

    # Dinp[:, i] = DD[:, i] * phat^{1/LT}
    Dinp = DD * (phat_flat ** (1.0 / LT))[:, None]
    return Dinp


# ─────────────────────────────────────────────────────────────────────────────
# LABOUR MARKET CLEARING
# ─────────────────────────────────────────────────────────────────────────────

def LMC(PQ, Dinp_om, J, N, B, VAL):
    """Return wage vector implied by labour market clearing."""
    PQ_vec = PQ.ravel(order='C')                    # (J*N,) row-major = MATLAB reshape(PQ',…)
    DDinpt = Dinp_om * PQ_vec[:, None]              # (J*N, N)

    DDDinpt = np.empty((J, N))
    for j in range(J):
        DDDinpt[j, :] = DDinpt[j * N:(j + 1) * N, :].sum(axis=0)

    wf0 = (B * DDDinpt).sum(axis=0) / VAL
    return wf0


# ─────────────────────────────────────────────────────────────────────────────
# TRADE-WEIGHTED TARIFF FACTOR  Fp[j,n] = sum_i lambda_{ni}/tau_{ni}
# ─────────────────────────────────────────────────────────────────────────────

def compute_Fp(Dinp, taup, J, N):
    Fp = np.empty((J, N))
    for j in range(J):
        blk = Dinp[j * N:(j + 1) * N, :] / taup[j * N:(j + 1) * N, :]
        Fp[j, :] = blk.sum(axis=1)                 # sum over exporters (cols)
    return Fp


# ─────────────────────────────────────────────────────────────────────────────
# EXPENDITURE MATRIX
# ─────────────────────────────────────────────────────────────────────────────

def expenditure(alphas, B, G, Dinp, taup, Fp, VAn, wf0, Sn, J, N):
    """Solve for expenditure PQ (J×N) from the IO-trade system."""
    I_F = 1.0 - Fp                                  # (J, N)

    # IA: block-diagonal (J*N × J*N)
    IA = np.zeros((J * N, J * N))
    for n in range(N):
        block = np.outer(alphas[:, n], I_F[:, n])   # (J, J)
        IA[n * J:(n + 1) * J, n * J:(n + 1) * J] = block

    # BP (J*N, N):  BP[j*N+n, i] = (1-B[j,i]) * (Dinp[j*N+n,i] / taup[j*N+n,i])
    Pit = Dinp / taup                               # (J*N, N)
    Bt = 1.0 - B                                    # (J, N)
    BP = np.empty_like(Pit)
    for j in range(J):
        BP[j * N:(j + 1) * N, :] = np.tile(Bt[j, :], (N, 1)) * Pit[j * N:(j + 1) * N, :]

    # NBP (N, J*N)
    NBP = np.zeros((N, J * N))
    for j in range(N):          # j here = country index (exporter)
        for n in range(N):      # n here = importer
            NBP[j, n * J:(n + 1) * J] = BP[n::N, j]

    NNBP = np.kron(NBP, np.ones((J, 1)))            # (J*N, J*N)
    GG = np.kron(np.ones((1, N)), G)                # (J*N, J*N)
    GP = GG * NNBP

    OM = np.eye(J * N) - (GP + IA)

    # RHS vectors
    Vb = (alphas * np.tile((wf0 * VAn)[None, :], (J, 1))).ravel(order='F')
    Bb = (-alphas * np.tile(Sn[None, :], (J, 1))).ravel(order='F')

    PQ_vec = np.linalg.solve(OM, Vb + Bb)
    PQ = PQ_vec.reshape((J, N), order='F')
    return PQ


# ─────────────────────────────────────────────────────────────────────────────
# MAIN EQUILIBRIUM SOLVER
# ─────────────────────────────────────────────────────────────────────────────

def equilibrium_LC(tau_hat, taup, alphas, T, B, G, Din, J, N,
                   VAn, Sn, vfactor=-0.2, tol=1e-7, maxit=10_000,
                   progress_cb=None):
    """
    Solve for counterfactual equilibrium wages.
    Returns: wf0, pf0, PQ, Fp, Dinp, ZW, Snp, c
    progress_cb(iter, wfmax) called every 100 iterations if supplied.
    """
    wf0 = np.ones(N)
    pf0 = np.ones((J, N))
    Snp = np.zeros(N)
    c = np.ones((J, N))
    Fp = np.zeros((J, N))
    Dinp = Din.copy()
    PQ = np.zeros((J, N))

    for e in range(int(maxit)):
        pf0, c = PH(wf0, tau_hat, T, B, G, Din, J, N, tol=tol * 0.01)

        Dinp = Dinprime(Din, tau_hat, c, T, J, N)
        Dinp_om = Dinp / taup
        Fp = compute_Fp(Dinp, taup, J, N)

        PQ = expenditure(alphas, B, G, Dinp, taup, Fp, VAn, wf0, Sn, J, N)

        PQ_vec = PQ.ravel(order='C')
        DP = Dinp_om * PQ_vec[:, None]
        LHS = DP.sum(axis=0)            # exports (N,)

        PF = PQ * Fp
        RHS = PF.sum(axis=0)            # imports (N,)

        Snp = RHS - LHS + Sn
        ZW2 = -Snp / VAn
        wf1 = wf0 * (1.0 - vfactor * ZW2 / np.maximum(wf0, 1e-300))

        wfmax = np.sum(np.abs(Snp))

        if progress_cb and e % 100 == 0:
            progress_cb(e, wfmax)

        wf0 = wf1

        if wfmax < tol:
            break

    ZW = RHS - LHS
    return wf0, pf0, PQ, Fp, Dinp, ZW, Snp, c


# ─────────────────────────────────────────────────────────────────────────────
# WELFARE DECOMPOSITION
# ─────────────────────────────────────────────────────────────────────────────

def Welfarelineal(PQ_all, Dinp_all, c_all, tau, taup, xbilattau, In, J, N):
    """
    Decompose welfare into Terms of Trade (ToT) and Volume of Trade (VoT).
    Returns: Welfare, ToT, VoT, ToTEjn, ToTMjn, VoTXjn, VotXjni, Xjni_dc
    All (N,) or (J,N) arrays.
    """
    PQ_vec_all = PQ_all.ravel(order='C')[:, None]   # (J*N, 1)
    Dinp_om_all = Dinp_all / taup
    xbilattau_all = PQ_vec_all * Dinp_om_all         # (J*N, N)

    with np.errstate(invalid='ignore', divide='ignore'):
        xbilatp = np.where(xbilattau != 0,
                           xbilattau_all / xbilattau, 0.0)
    xbtau = xbilattau * (tau - 1.0)
    xbtautcre = xbilattau * (taup - 1.0)

    Xjni_dc = np.zeros((J * N, N))
    votXjni = np.zeros((J * N, N))
    tcreXjni = np.zeros((J * N, N))

    for j in range(J):
        c_j_m1 = c_all[j, :] - 1.0                  # (N,) exporter cost changes
        for n in range(N):
            row = n + j * N
            Xjni_dc[row, :] = xbilattau[row, :] * c_j_m1
            rel_change = (xbilatp[row, :] - 1.0) - c_j_m1
            votXjni[row, :] = xbtau[row, :] * rel_change
            xbtc = xbtautcre[row, :].copy()
            xbtc[n] = 0.0
            tcreXjni[row, :] = xbtc * rel_change

    ToTEjn = np.zeros((J, N))
    ToTMjn = np.zeros((J, N))
    VoTXjn = np.zeros((J, N))

    for n in range(N):
        for j in range(J):
            row = n + j * N
            ToTEjn[j, n] = Xjni_dc[j * N:(j + 1) * N, n].sum()
            ToTMjn[j, n] = np.nansum(Xjni_dc[row, :])
            VoTXjn[j, n] = np.nansum(votXjni[row, :])

    ToT = (ToTEjn.sum(axis=0) - ToTMjn.sum(axis=0)) / In
    VoT = np.nansum(VoTXjn, axis=0) / In
    Welfare = ToT + VoT

    return Welfare, ToT, VoT, ToTEjn, ToTMjn, VoTXjn, votXjni, Xjni_dc


# ─────────────────────────────────────────────────────────────────────────────
# INCOME
# ─────────────────────────────────────────────────────────────────────────────

def income_fn(B, xbilattau, taup, Fp, Sn, J, N):
    """Compute income In, value added VAn, tariff revenue TR (all N-vectors)."""
    xbilatp = xbilattau * taup
    A = xbilatp.sum(axis=1)                         # row sums → (J*N,)
    X0 = np.empty((J, N))
    for j in range(J):
        X0[j, :] = A[j * N:(j + 1) * N]            # total expenditure by (sector,country)

    GO = np.empty((J, N))
    for j in range(J):
        GO[j, :] = xbilattau[j * N:(j + 1) * N, :].sum(axis=1)

    VAjn = GO * B
    VAn = VAjn.sum(axis=0)
    TR = (X0 * (1.0 - Fp)).sum(axis=0)
    In = VAn + TR - Sn
    return In, VAn, TR


# ─────────────────────────────────────────────────────────────────────────────
# TARIFF BLOC UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def freeze_intra_bloc_tariffs(tau, taup, bloc_members, J, N):
    """World tariffs change but intra-bloc tariffs stay at base (Scenario 3B)."""
    taup_mod = taup.copy()
    for j in range(J):
        for exp in bloc_members:
            for imp in bloc_members:
                if exp != imp:
                    taup_mod[j * N + exp, imp] = tau[j * N + exp, imp]
    return taup_mod


def apply_only_bloc_tariffs(tau, taupdata, bloc_members, J, N):
    """Only intra-bloc tariffs change; rest stays at base (Scenario 3C)."""
    taup_mod = tau.copy()
    for j in range(J):
        for exp in bloc_members:
            for imp in bloc_members:
                if exp != imp:
                    taup_mod[j * N + exp, imp] = taupdata[j * N + exp, imp]
    return taup_mod
