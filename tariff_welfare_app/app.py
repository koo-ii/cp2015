"""
Trade Policy Welfare Analysis – Streamlit Web App
==================================================
Implements the Caliendo-Parro (2015) quantitative trade model.
Computes welfare effects of tariff changes across three scenarios:
  3A. World tariffs change (1993 → 2005)
  3B. World tariffs change but intra-bloc tariffs stay fixed
  3C. Only intra-bloc tariffs change

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Deploy to Streamlit Cloud by pushing the folder to GitHub and connecting it at
share.streamlit.io.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

from model import (
    equilibrium_LC, Welfarelineal, income_fn,
    freeze_intra_bloc_tariffs, apply_only_bloc_tariffs,
)
from data_loading import load_raw_data, build_base_equilibrium

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Trade Welfare Analyser",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path(__file__).parent / "data"
BASE_CACHE_FILE = DATA_DIR / "base_equilibrium.npz"

# ─────────────────────────────────────────────────────────────────────────────
# CACHED DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def get_raw_data():
    return load_raw_data(DATA_DIR)


@st.cache_resource(show_spinner=False)
def get_base_equilibrium():
    """
    Load the pre-computed base equilibrium from disk (instantaneous), or build
    it from scratch if the cache file doesn't exist yet.

    - @st.cache_resource means this is computed once per server process and
      shared across all users and browser sessions — no recomputation on refresh.
    - The .npz file (written by precompute_base.py) makes restarts instant too.
    """
    if BASE_CACHE_FILE.exists():
        data = np.load(BASE_CACHE_FILE, allow_pickle=False)
        raw = get_raw_data()
        return dict(
            alphas=data["alphas"],
            T=data["T"],
            B=data["B"],
            G=data["G"],
            Din=data["Din"],
            VAn=data["VAn"],
            Sn=data["Sn"],
            X0=data["X0"],
            F=data["F"],
            xbilattau=data["xbilattau"],
            tau=data["tau"],
            In=data["In"],
            J=int(data["J"]),
            N=int(data["N"]),
            tradeable=int(data["tradeable"]),
            nontradeable=int(data["nontradeable"]),
            countrynames=raw["countrynames"],
            tradeablesnames=raw["tradeablesnames"],
            nontradeablesnames=raw["nontradeablesnames"],
        )
    else:
        # Fallback: compute on first run, then save for next time
        raw = get_raw_data()
        base = build_base_equilibrium(raw, progress_cb=None, tol=1e-6)
        np.savez_compressed(
            BASE_CACHE_FILE,
            alphas=base["alphas"], T=base["T"], B=base["B"], G=base["G"],
            Din=base["Din"], VAn=base["VAn"], Sn=base["Sn"], X0=base["X0"],
            F=base["F"], xbilattau=base["xbilattau"], tau=base["tau"],
            In=base["In"], J=np.array(base["J"]), N=np.array(base["N"]),
            tradeable=np.array(base["tradeable"]),
            nontradeable=np.array(base["nontradeable"]),
        )
        return base


# ─────────────────────────────────────────────────────────────────────────────
# COUNTERFACTUAL RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def run_counterfactuals(base: dict, bloc_indices: list[int], tol: float) -> dict:
    """
    Run the three counterfactual scenarios given a bloc selection.
    Returns a dict of results for display.
    """
    N       = base["N"]
    J       = base["J"]
    tradeable = base["tradeable"]
    nontradeable = base["nontradeable"]
    alphas  = base["alphas"]
    T       = base["T"]
    B       = base["B"]
    G       = base["G"]
    Din     = base["Din"]
    VAn     = base["VAn"]
    Sn      = base["Sn"]
    xbilattau = base["xbilattau"]
    In      = base["In"]

    raw = get_raw_data()
    tau1993_raw = raw["tau1993_raw"]
    tau2005_raw = raw["tau2005_raw"]

    # Rebuild tariff matrices for counterfactual
    tau   = np.vstack([1.0 + tau1993_raw / 100.0, np.ones((nontradeable * N, N))])
    taup0 = np.vstack([1.0 + tau2005_raw / 100.0, np.ones((nontradeable * N, N))])

    solver_kw = dict(
        alphas=alphas, T=T, B=B, G=G, Din=Din, J=J, N=N,
        VAn=VAn, Sn=Sn, vfactor=-0.2, tol=tol,
    )

    results = {}

    # ── 3A: World tariffs (1993→2005) ────────────────────────────────────────
    tau_hat_all = taup0 / tau
    w_all, pf_all, PQ_all, Fp_all, Dinp_all, ZW, Snp_all, c_all = equilibrium_LC(
        tau_hat_all, taup0, **solver_kw)

    P_all = np.prod(pf_all ** alphas, axis=0)
    W_all = w_all / P_all

    PQ_vec = PQ_all.ravel(order='C')[:, None]
    Dinp_om = Dinp_all / taup0
    xbt_all = PQ_vec * Dinp_om                          # (J*N, N) physical

    (Wel_all, ToT_all, VoT_all,
     ToTEjn_all, ToTMjn_all, VoTXjn_all,
     VotXjni_all, Xjni_dc_all) = Welfarelineal(
        PQ_all, Dinp_all, c_all, tau, taup0, xbilattau, In, J, N)

    results["all"] = dict(
        W=W_all, welfare=Wel_all, ToT=ToT_all, VoT=VoT_all,
        ToTEjn=ToTEjn_all, ToTMjn=ToTMjn_all, VoTXjn=VoTXjn_all,
        VotXjni=VotXjni_all, Xjni_dc=Xjni_dc_all,
        xbt=xbt_all, Snp=Snp_all,
    )

    # ── 3B: World without bloc ────────────────────────────────────────────────
    taup_nN = freeze_intra_bloc_tariffs(tau, taup0, bloc_indices, J, N)
    tau_hat_nN = taup_nN / tau
    w_nN, pf_nN, PQ_nN, Fp_nN, Dinp_nN, _, _, c_nN = equilibrium_LC(
        tau_hat_nN, taup_nN, **solver_kw)

    P_nN = np.prod(pf_nN ** alphas, axis=0)
    W_nN = w_nN / P_nN

    PQ_vec_nN = PQ_nN.ravel(order='C')[:, None]
    Dinp_om_nN = Dinp_nN / taup_nN
    xbt_nN = PQ_vec_nN * Dinp_om_nN

    (Wel_nN, ToT_nN, VoT_nN,
     ToTEjn_nN, ToTMjn_nN, VoTXjn_nN,
     VotXjni_nN, Xjni_dc_nN) = Welfarelineal(
        PQ_nN, Dinp_nN, c_nN, tau, taup_nN, xbilattau, In, J, N)

    results["nN"] = dict(
        W=W_nN, welfare=Wel_nN, ToT=ToT_nN, VoT=VoT_nN,
        ToTEjn=ToTEjn_nN, ToTMjn=ToTMjn_nN, VoTXjn=VoTXjn_nN,
        VotXjni=VotXjni_nN, Xjni_dc=Xjni_dc_nN,
        xbt=xbt_nN,
    )

    # ── 3C: Only bloc tariffs ─────────────────────────────────────────────────
    taup_oN = apply_only_bloc_tariffs(tau, taup0, bloc_indices, J, N)
    tau_hat_oN = taup_oN / tau
    w_oN, pf_oN, PQ_oN, Fp_oN, Dinp_oN, _, Snp_oN, c_oN = equilibrium_LC(
        tau_hat_oN, taup_oN, **solver_kw)

    P_oN = np.prod(pf_oN ** alphas, axis=0)
    W_oN = w_oN / P_oN

    PQ_vec_oN = PQ_oN.ravel(order='C')[:, None]
    Dinp_om_oN = Dinp_oN / taup_oN
    xbt_oN = PQ_vec_oN * Dinp_om_oN

    (Wel_oN, ToT_oN, VoT_oN,
     ToTEjn_oN, ToTMjn_oN, VoTXjn_oN,
     VotXjni_oN, Xjni_dc_oN) = Welfarelineal(
        PQ_oN, Dinp_oN, c_oN, tau, taup_oN, xbilattau, In, J, N)

    results["oN"] = dict(
        W=W_oN, welfare=Wel_oN, ToT=ToT_oN, VoT=VoT_oN,
        ToTEjn=ToTEjn_oN, ToTMjn=ToTMjn_oN, VoTXjn=VoTXjn_oN,
        VotXjni=VotXjni_oN, Xjni_dc=Xjni_dc_oN,
        xbt=xbt_oN, Snp=Snp_oN,
    )

    # ── Extra: bloc effect given world tariff changes (3A relative to 3B) ────
    with np.errstate(invalid='ignore', divide='ignore'):
        g_extra = np.where(xbt_nN != 0, xbt_all / xbt_nN, 1.0)
    xbt_extra = g_extra * xbilattau

    results["extra"] = dict(
        W=W_all / W_nN,
        welfare=(1 + Wel_all) / (1 + Wel_nN) - 1,
        ToT=(1 + ToT_all) / (1 + ToT_nN) - 1,
        VoT=(1 + VoT_all) / (1 + VoT_nN) - 1,
        xbt=xbt_extra,
    )

    results["In"] = In
    return results


# ─────────────────────────────────────────────────────────────────────────────
# CHART HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def welfare_bar_chart(values_pct: np.ndarray, countries: list,
                      title: str, highlight: list = None) -> go.Figure:
    colors = ["#2563eb" if (highlight and i in highlight) else "#94a3b8"
              for i in range(len(countries))]
    fig = go.Figure(go.Bar(
        x=countries,
        y=values_pct,
        marker_color=colors,
        text=[f"{v:+.2f}%" for v in values_pct],
        textposition="outside",
        hovertemplate="%{x}<br>%{y:.3f}%<extra></extra>",
    ))
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.update_layout(
        title=title, yaxis_title="% change",
        xaxis_tickangle=-45, height=420,
        margin=dict(t=50, b=10, l=10, r=10),
        plot_bgcolor="white", paper_bgcolor="white",
        yaxis=dict(gridcolor="#e5e7eb"),
    )
    return fig


def welfare_table(scenario_name: str, countries: list, bloc_idx: list,
                  welfare: np.ndarray, ToT: np.ndarray, VoT: np.ndarray,
                  W: np.ndarray) -> pd.DataFrame:
    rows = []
    for i, name in enumerate(countries):
        rows.append({
            "Country": f"{'★ ' if i in bloc_idx else ''}{name}",
            "Total Welfare": f"{welfare[i]*100:+.3f}%",
            "Terms of Trade": f"{ToT[i]*100:+.3f}%",
            "Volume of Trade": f"{VoT[i]*100:+.3f}%",
            "Real Wage": f"{(W[i]-1)*100:+.3f}%",
        })
    return pd.DataFrame(rows)


def import_growth_heatmap(xbt_new: np.ndarray, xbt_base: np.ndarray,
                           countries: list, bloc_idx: list) -> go.Figure:
    n = len(countries)
    # Aggregate over sectors
    imp_base = np.zeros((n, n))
    imp_new  = np.zeros((n, n))
    J = xbt_base.shape[0] // n
    for i in range(n):
        imp_base[i, :] = xbt_base[i::n, :].sum(axis=0)
        imp_new[i, :]  = xbt_new[i::n, :].sum(axis=0)

    with np.errstate(invalid='ignore', divide='ignore'):
        growth = np.where(imp_base > 0, 100 * (imp_new / imp_base - 1), np.nan)

    bloc_countries = [countries[i] for i in bloc_idx]
    idx = bloc_idx
    sub = growth[np.ix_(idx, idx)]

    fig = go.Figure(go.Heatmap(
        z=sub,
        x=bloc_countries,
        y=bloc_countries,
        colorscale="RdBu",
        zmid=0,
        text=[[f"{v:.1f}%" if not np.isnan(v) else "—" for v in row] for row in sub],
        texttemplate="%{text}",
        hovertemplate="From %{y} → To %{x}<br>Import growth: %{z:.2f}%<extra></extra>",
    ))
    fig.update_layout(
        title="Import Growth Within Bloc (%)",
        height=420, margin=dict(t=50, b=10, l=10, r=10),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.title("⚙️ Configuration")

        st.subheader("Solver settings")
        tol_exp = st.slider("Counterfactual tolerance (10^x)", -4, -7, -6, step=-1)
        tol = 10 ** tol_exp
        st.caption(f"tol = {tol:.0e}  — applies to counterfactual solves only; base is pre-cached")

        st.divider()
        st.subheader("Trade bloc selection")
        st.caption("Select ≥ 2 countries to form the trade bloc (e.g. NAFTA = Canada, Mexico, USA).")

        raw = get_raw_data()
        country_list = raw["countrynames"]
        sector_list  = raw["tradeablesnames"]

        selected_names = st.multiselect(
            "Bloc members",
            options=country_list,
            default=["Canada", "Mexico", "USA"],
        )

        if len(selected_names) < 2:
            st.warning("Select at least 2 countries.")
            st.stop()

        bloc_indices = [country_list.index(n) for n in selected_names]

        st.divider()
        st.subheader("Output sectors")
        all_sectors = st.checkbox("Show all tradeable sectors", value=True)
        if not all_sectors:
            selected_sectors = st.multiselect(
                "Sectors for charts", options=sector_list, default=sector_list[:5])
        else:
            selected_sectors = sector_list

        sector_indices = [sector_list.index(s) for s in selected_sectors]

        st.divider()
        run_btn = st.button("▶ Run Analysis", type="primary", use_container_width=True)

    # ── Main area ─────────────────────────────────────────────────────────────
    st.title("🌐 Trade Policy Welfare Analysis")
    st.markdown(
        "Quantitative general-equilibrium model based on "
        "[Caliendo & Parro (2015)](https://doi.org/10.1093/restud/rdu035). "
        "Analyses welfare, terms-of-trade, and volume-of-trade effects of "
        "tariff changes for a user-configured trade bloc."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Countries", raw["N"])
    col2.metric("Sectors (total)", raw["J"])
    col3.metric("Tradeable sectors", raw["tradeable"])

    st.divider()

    if not run_btn:
        st.info(
            "👈 Select a trade bloc in the sidebar and press **Run Analysis** to start. "
            "The base equilibrium is computed once and cached — counterfactual scenarios "
            "run on top of it whenever you change the bloc."
        )

        st.subheader("How it works")
        st.markdown("""
**Three counterfactual scenarios are computed:**

| Scenario | Description |
|---|---|
| **3A – World** | All tariffs change from 1993 to 2005 levels |
| **3B – World without Bloc** | World tariffs change, but intra-bloc tariffs stay at 1993 levels |
| **3C – Bloc only** | Only intra-bloc tariffs change; rest of world stays at 1993 |

**Bloc effect** is computed as 3A relative to 3B — the marginal contribution of bloc tariff changes.

**Welfare decomposition** follows Caliendo-Parro:
- **Terms of Trade (ToT)**: how changes in relative prices benefit/harm a country
- **Volume of Trade (VoT)**: how changes in trade volumes (via tariff distortions) affect welfare
""")
        return

    # ── Load base equilibrium (from disk cache or compute once) ──────────────
    cached_from_disk = BASE_CACHE_FILE.exists()
    with st.spinner("Loading base equilibrium…" if cached_from_disk
                    else "Building base equilibrium for the first time (≈60s, saved to disk afterwards)…"):
        base = get_base_equilibrium()

    if not cached_from_disk:
        st.info("Base equilibrium computed and saved to disk. Future runs will load instantly.")

    # ── Run counterfactuals ───────────────────────────────────────────────────
    prog = st.progress(0, text="Running counterfactual scenarios…")

    with st.spinner(f"Running 3 scenarios for bloc: {', '.join(selected_names)}…"):
        try:
            results = run_counterfactuals(base, bloc_indices, tol)
        except Exception as e:
            st.error(f"Solver error: {e}")
            st.exception(e)
            return

    prog.progress(100, text="Done ✓")
    st.success(f"Analysis complete for bloc: {', '.join(selected_names)}")
    st.divider()

    N            = base["N"]
    countries    = base["countrynames"]
    In           = results["In"]
    tradeable    = base["tradeable"]

    # ── Tab layout ────────────────────────────────────────────────────────────
    tab_bloc, tab_world, tab_extra, tab_data = st.tabs([
        "🏛️ Bloc Tariffs (3C)", "🌍 World Tariffs (3A)", "⚖️ Bloc vs World", "📊 Raw Tables"
    ])

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 1: BLOC ONLY (3C)
    # ═════════════════════════════════════════════════════════════════════════
    with tab_bloc:
        r = results["oN"]
        st.subheader("Effects of intra-bloc tariff changes only (Scenario 3C)")
        st.caption("Simulates a world where only the selected bloc reduces tariffs.")

        c1, c2 = st.columns([3, 2])

        with c1:
            fig = welfare_bar_chart(
                r["welfare"] * 100, countries,
                "Total Welfare Effect by Country",
                highlight=bloc_indices,
            )
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            df = welfare_table("3C", countries, bloc_indices,
                               r["welfare"], r["ToT"], r["VoT"], r["W"])
            st.dataframe(df, hide_index=True, height=420)

        st.subheader("Terms of Trade vs Volume of Trade")
        c3, c4 = st.columns(2)
        with c3:
            fig2 = welfare_bar_chart(r["ToT"] * 100, countries,
                                     "Terms of Trade Effect", highlight=bloc_indices)
            st.plotly_chart(fig2, use_container_width=True)
        with c4:
            fig3 = welfare_bar_chart(r["VoT"] * 100, countries,
                                     "Volume of Trade Effect", highlight=bloc_indices)
            st.plotly_chart(fig3, use_container_width=True)

        st.subheader("Import growth within bloc")
        fig4 = import_growth_heatmap(r["xbt"], base["xbilattau"], countries, bloc_indices)
        st.plotly_chart(fig4, use_container_width=True)

        st.subheader("Sectoral decomposition")
        country_pick = st.selectbox("Country for sector breakdown",
                                    selected_names, key="sec_bloc")
        n_idx = country_list.index(country_pick)
        tot_vals = (r["ToTEjn"][sector_indices, n_idx] - r["ToTMjn"][sector_indices, n_idx]) / In[n_idx] * 100
        vot_vals = r["VoTXjn"][sector_indices, n_idx] / In[n_idx] * 100
        fig5 = go.Figure()
        fig5.add_trace(go.Bar(name="ToT", x=selected_sectors, y=tot_vals, marker_color="#2563eb"))
        fig5.add_trace(go.Bar(name="VoT", x=selected_sectors, y=vot_vals, marker_color="#f59e0b"))
        fig5.update_layout(barmode="group",
                           title=f"Sectoral Welfare Decomposition — {country_pick}",
                           yaxis_title="% of income", xaxis_tickangle=-45, height=420,
                           plot_bgcolor="white", yaxis=dict(gridcolor="#e5e7eb"),
                           margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig5, use_container_width=True)

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 2: WORLD (3A)
    # ═════════════════════════════════════════════════════════════════════════
    with tab_world:
        r = results["all"]
        st.subheader("Effects of world-wide tariff changes (Scenario 3A)")
        st.caption("All countries reduce tariffs from 1993 to 2005 levels.")

        c1, c2 = st.columns([3, 2])
        with c1:
            fig = welfare_bar_chart(r["welfare"] * 100, countries,
                                    "Total Welfare Effect by Country", highlight=bloc_indices)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            df = welfare_table("3A", countries, bloc_indices,
                               r["welfare"], r["ToT"], r["VoT"], r["W"])
            st.dataframe(df, hide_index=True, height=420)

        c3, c4 = st.columns(2)
        with c3:
            fig2 = welfare_bar_chart(r["ToT"] * 100, countries,
                                     "Terms of Trade", highlight=bloc_indices)
            st.plotly_chart(fig2, use_container_width=True)
        with c4:
            fig3 = welfare_bar_chart(r["VoT"] * 100, countries,
                                     "Volume of Trade", highlight=bloc_indices)
            st.plotly_chart(fig3, use_container_width=True)

        st.subheader("Sectoral decomposition")
        country_pick2 = st.selectbox("Country for sector breakdown",
                                     selected_names, key="sec_world")
        n_idx2 = country_list.index(country_pick2)
        tot_vals2 = (r["ToTEjn"][sector_indices, n_idx2] - r["ToTMjn"][sector_indices, n_idx2]) / In[n_idx2] * 100
        vot_vals2 = r["VoTXjn"][sector_indices, n_idx2] / In[n_idx2] * 100
        fig6 = go.Figure()
        fig6.add_trace(go.Bar(name="ToT", x=selected_sectors, y=tot_vals2, marker_color="#2563eb"))
        fig6.add_trace(go.Bar(name="VoT", x=selected_sectors, y=vot_vals2, marker_color="#f59e0b"))
        fig6.update_layout(barmode="group",
                           title=f"Sectoral Welfare Decomposition — {country_pick2}",
                           yaxis_title="% of income", xaxis_tickangle=-45, height=420,
                           plot_bgcolor="white", yaxis=dict(gridcolor="#e5e7eb"),
                           margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig6, use_container_width=True)

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 3: BLOC VS WORLD
    # ═════════════════════════════════════════════════════════════════════════
    with tab_extra:
        r_extra = results["extra"]
        r_oN = results["oN"]
        r_all = results["all"]

        st.subheader("Marginal effect of the bloc given world tariff changes")
        st.caption(
            "This isolates the bloc's tariff changes from the world effect. "
            "Computed as Scenario 3A divided by Scenario 3B."
        )

        c1, c2 = st.columns([3, 2])
        with c1:
            fig = welfare_bar_chart(r_extra["welfare"] * 100, countries,
                                    "Bloc Effect (3A / 3B – 1)", highlight=bloc_indices)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            rows_extra = []
            for i, name in enumerate(countries):
                rows_extra.append({
                    "Country": f"{'★ ' if i in bloc_indices else ''}{name}",
                    "Bloc Effect (Total)": f"{r_extra['welfare'][i]*100:+.3f}%",
                    "Bloc ToT": f"{r_extra['ToT'][i]*100:+.3f}%",
                    "Bloc VoT": f"{r_extra['VoT'][i]*100:+.3f}%",
                    "Real Wage Ratio": f"{(r_extra['W'][i]-1)*100:+.3f}%",
                })
            st.dataframe(pd.DataFrame(rows_extra), hide_index=True, height=420)

        # Comparison: bloc-only vs bloc-given-world
        st.subheader("Comparison: 3C (bloc only) vs bloc effect given world tariffs")
        compare_rows = []
        for n in bloc_indices:
            compare_rows.append({
                "Country": countries[n],
                "3C Welfare (bloc only)": f"{r_oN['welfare'][n]*100:+.3f}%",
                "Bloc effect in world context": f"{r_extra['welfare'][n]*100:+.3f}%",
                "3A Welfare (full world)": f"{r_all['welfare'][n]*100:+.3f}%",
            })
        st.dataframe(pd.DataFrame(compare_rows), hide_index=True)

        st.subheader("Import growth within bloc (bloc effect on world)")
        fig7 = import_growth_heatmap(r_extra["xbt"], base["xbilattau"], countries, bloc_indices)
        st.plotly_chart(fig7, use_container_width=True)

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 4: RAW TABLES
    # ═════════════════════════════════════════════════════════════════════════
    with tab_data:
        st.subheader("Download results")

        scenario_labels = {
            "oN": "Scenario 3C – Bloc only",
            "all": "Scenario 3A – World tariffs",
            "nN": "Scenario 3B – World without bloc",
        }

        frames = {}
        for key, label in scenario_labels.items():
            r = results[key]
            frames[key] = pd.DataFrame({
                "Country": countries,
                "Bloc member": ["Yes" if i in bloc_indices else "No" for i in range(N)],
                "Welfare (%)": (r["welfare"] * 100).round(4),
                "Terms of Trade (%)": (r["ToT"] * 100).round(4),
                "Volume of Trade (%)": (r["VoT"] * 100).round(4),
                "Real Wage change (%)": ((r["W"] - 1) * 100).round(4),
            })

        chosen = st.radio("Scenario", list(scenario_labels.values()),
                          horizontal=True)
        chosen_key = [k for k, v in scenario_labels.items() if v == chosen][0]
        df_show = frames[chosen_key]
        st.dataframe(df_show, hide_index=True, use_container_width=True)

        csv_all = pd.concat([
            f.assign(Scenario=lbl)
            for (k, lbl), (_, f) in zip(scenario_labels.items(), frames.items())
        ]).to_csv(index=False)

        st.download_button(
            "⬇️ Download all scenarios (CSV)",
            data=csv_all,
            file_name="tariff_welfare_results.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
