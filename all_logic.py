# Dependencies: streamlit, pandas, numpy, plotly, openpyxl
from __future__ import annotations

import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="LLM Eco‑Bench Studio", layout="wide")

# (Removed custom CSS theme to rely on Streamlit's built-in light theme)


# -------------------- Constants & helpers --------------------
REQUIRED_COLS = [
    "Prompt",
    "Model",
    "Answer quality",
    "Electricity consumption (Wh)",
    "CO2 emission (g)",
    "Inference timing (seconds)",
]

CANONICAL = {
    "prompt": "Prompt",
    "model": "Model",
    "answer quality": "Answer quality",
    "answer_quality": "Answer quality",
    "electricity consumption (wh)": "Electricity consumption (Wh)",
    "electricity (wh)": "Electricity consumption (Wh)",
    "energy (wh)": "Electricity consumption (Wh)",
    "co2 emission (g)": "CO2 emission (g)",
    "co₂ emission (g)": "CO2 emission (g)",
    "inference timing (seconds)": "Inference timing (seconds)",
    "latency (s)": "Inference timing (seconds)",
}

NUMERIC = [
    "Answer quality",
    "Electricity consumption (Wh)",
    "CO2 emission (g)",
    "Inference timing (seconds)",
]

DERIVED = [
    ("Wh per quality", "Electricity consumption (Wh)", "Answer quality", "/"),
    ("Quality per Wh", "Answer quality", "Electricity consumption (Wh)", "/"),
    ("Quality per second", "Answer quality", "Inference timing (seconds)", "/"),
    ("CO2 per Wh", "CO2 emission (g)", "Electricity consumption (Wh)", "/"),
]

GOOD_UP = ["Answer quality"]
GOOD_DOWN = ["Electricity consumption (Wh)", "CO2 emission (g)", "Inference timing (seconds)"]
ALL_METRICS = GOOD_UP + GOOD_DOWN


def _coerce_numeric(s: pd.Series, comma_decimal: bool | None) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s
    x = s.astype(str).str.strip()
    # strip non-numeric (keep signs, decimal, exponent, comma/dot)
    x = x.str.replace(r"[^\d,\.\-eE+]", "", regex=True).str.replace("\u00A0", "", regex=False).str.replace(" ", "",
                                                                                                           regex=False)

    if comma_decimal is None:
        comma_decimal = (x.str.contains(",", regex=False).sum() > x.str.contains(r"\.", regex=True).sum())

    if comma_decimal:
        # remove thousand dots, then comma->dot
        x = x.str.replace(r"\.(?=\d{3}(\D|$))", "", regex=True)
        x = x.str.replace(",", ".", regex=False)
    else:
        # remove thousands commas
        x = x.str.replace(r",(?!\d{1,3}\b)", "", regex=True)
        x = x.str.replace(",", "", regex=False)

    return pd.to_numeric(x, errors="coerce")


def canonicalize(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {c: CANONICAL.get(str(c).strip().lower(), c) for c in df.columns}
    return df.rename(columns=mapping)


def load_table(file_bytes: bytes, is_csv: bool, sheet: str | None) -> pd.DataFrame:
    if is_csv:
        # try various encodings
        txt = None
        for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                txt = file_bytes.decode(enc)
                break
            except Exception:
                continue
        if txt is None:
            txt = file_bytes.decode("utf-8", errors="ignore")
        # Sniff delimiter first
        try:
            return pd.read_csv(io.StringIO(txt), sep=None, engine="python")
        except Exception:
            pass
        # common fallbacks
        for sep in ("\t", ";", r"\s+"):
            try:
                return pd.read_csv(io.StringIO(txt), sep=sep, engine="python")
            except Exception:
                continue
        return pd.read_csv(io.StringIO(txt), sep=",", engine="python")
    else:
        kw = {"sheet_name": sheet} if sheet else {}
        return pd.read_excel(io.BytesIO(file_bytes), **kw)


def clean_table(df: pd.DataFrame, comma_decimal: bool | None) -> pd.DataFrame:
    df = canonicalize(df)

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}")

    for c in NUMERIC:
        df[c] = _coerce_numeric(df[c], comma_decimal)
    df["Model"] = df["Model"].astype(str).str.strip()

    # Derived
    for new_col, a, b, op in DERIVED:
        with np.errstate(divide="ignore", invalid="ignore"):
            if op == "/":
                df[new_col] = df[a] / df[b]
    # Replace infs
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df


def normalize_0_100(df: pd.DataFrame, cols: list[str], invert: list[str] | None = None) -> pd.DataFrame:
    out = df.copy()
    invert = set(invert or [])
    for c in cols:
        v = out[c].to_numpy(dtype=float)
        if np.all(np.isnan(v)):
            out[c] = np.nan
            continue
        lo, hi = np.nanmin(v), np.nanmax(v)
        if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo == 0:
            out[c] = 50.0
        else:
            out[c] = (v - lo) / (hi - lo) * 100.0
        if c in invert:
            out[c] = 100.0 - out[c]
    return out


def aggregate_by_model(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("Model", as_index=False).agg({
        "Answer quality": "mean",
        "Electricity consumption (Wh)": "mean",
        "CO2 emission (g)": "mean",
        "Inference timing (seconds)": "mean",
        "Prompt": "count",
    }).rename(columns={"Prompt": "#Prompts"})


# -------------------- Sidebar --------------------
# ---- Redesigned Sidebar (expanders + header card) ----
st.sidebar.header("🌞 Eco‑Bench Studio")
st.sidebar.caption("Weighted scoring · New visuals")

with st.sidebar.expander("📁 Data & Import", expanded=True):
    file = st.file_uploader("Upload Excel/CSV", type=["xlsx", "xls", "csv"])
    fmt = st.selectbox("Decimal format", ["Auto", "Comma (1,23)", "Dot (1.23)"], index=0)
    comma_decimal = None if fmt == "Auto" else (fmt.startswith("Comma"))
    sheet_name = st.text_input("Excel sheet name (optional)")
    show_preview = st.checkbox("Show data preview", value=False)

with st.sidebar.expander("🔎 Filtering & Grouping", expanded=True):
    row_filters = st.checkbox("Enable Prompt/Model filters", value=True)
    agg_models = st.checkbox("Aggregate per model (mean)", value=True)

with st.sidebar.expander("⚖️ EcoScore Weights", expanded=True):
    q_w = st.slider("Weight: Quality", 0, 100, 40)
    wh_w = st.slider("Weight: Electricity", 0, 100, 25)
    co2_w = st.slider("Weight: CO₂", 0, 100, 20)
    sec_w = st.slider("Weight: Time", 0, 100, 15)

with st.sidebar.expander("🎨 Visual Options", expanded=False):
    log_wh = st.checkbox("Log scale: Wh", value=False)
    log_sec = st.checkbox("Log scale: Time", value=False)
    log_co2 = st.checkbox("Log scale: CO₂", value=False)
    nbins_x = st.slider("2D density bins (X)", 10, 120, 40, 2)
    nbins_y = st.slider("2D density bins (Y)", 10, 120, 40, 2)
    rank_top_n = st.slider("Show top N in ranking", 3, 50, 12)

# -------------------- Data load --------------------
if file is None:
    st.title("LLM Eco‑Bench Studio")
    st.write(
        "Upload an **Excel (.xlsx/.xls)** or **CSV** with columns: \n\n"
        "`Prompt`, `Model`, `Answer quality`, `Electricity consumption (Wh)`, `CO2 emission (g)`, `Inference timing (seconds)`"
    )
    st.info("Tip: use the sliders to tune the EcoScore weighting.")
    st.stop()

is_csv = file.name.lower().endswith(".csv")
try:
    base = load_table(file.read(), is_csv, sheet_name or None)
    data = clean_table(base.copy(), comma_decimal)
except Exception as e:
    st.error(f"Could not load/clean data: {e}")
    st.stop()

# Optional filters
if row_filters:
    c1, c2 = st.columns(2)
    with c1:
        p_opts = ["(All)"] + sorted([p for p in data["Prompt"].dropna().astype(str).unique()])
        sel_p = st.selectbox("Filter by Prompt", p_opts, index=0)
    with c2:
        m_opts = ["(All)"] + sorted(data["Model"].unique().tolist())
        sel_m = st.multiselect("Filter by Model(s)", m_opts, default=["(All)"])

    mask = pd.Series(True, index=data.index)
    if sel_p != "(All)":
        mask &= data["Prompt"].astype(str) == sel_p
    if sel_m and "(All)" not in sel_m:
        mask &= data["Model"].isin(sel_m)
    data = data.loc[mask].copy()

if data.empty:
    st.warning("No data after filtering.")
    st.stop()

# Aggregate toggle
work = aggregate_by_model(data) if agg_models else data.copy()

# Normalized 0..100 for scoring and heatmaps (invert bad metrics)
norm = normalize_0_100(work[["Model"] + ALL_METRICS], ALL_METRICS, invert=GOOD_DOWN)

# EcoScore (weighted)
w = np.array([q_w, wh_w, co2_w, sec_w], dtype=float)
if w.sum() == 0:
    w = np.array([1, 1, 1, 1], dtype=float)
w = w / w.sum()

work = work.merge(norm, on="Model", suffixes=("", "_norm"))
work["EcoScore"] = (
        work["Answer quality_norm"] * w[0]
        + work["Electricity consumption (Wh)_norm"] * w[1]
        + work["CO2 emission (g)_norm"] * w[2]
        + work["Inference timing (seconds)_norm"] * w[3]
)

# -------------------- KPIs --------------------
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.metric("Models", work["Model"].nunique())
with k2:
    st.metric("Avg quality", f"{data['Answer quality'].mean():.2f}")
with k3:
    st.metric("Median Wh", f"{data['Electricity consumption (Wh)'].median():.2f}")
with k4:
    st.metric("Median CO₂ (g)", f"{data['CO2 emission (g)'].median():.2f}")

if show_preview:
    st.subheader("Data preview (cleaned)")
    st.dataframe(data, use_container_width=True, height=320)

# -------------------- Tabs --------------------
tabs = st.tabs([
    "Ranking (EcoScore)",
    "Trade‑off Map",
    "Distributions",
    "ECDF (Time & Wh)",
    "Correlation Explorer",
    "Treemap",
    "Summary Heatmap",
])

# 1) Ranking (EcoScore) – horizontal bars (distinct look vs grouped bars)
with tabs[0]:
    st.subheader("Model ranking by weighted EcoScore (0–100)")
    rank = work[["Model", "EcoScore"]].dropna().sort_values("EcoScore", ascending=False).head(rank_top_n)
    if rank.empty:
        st.info("Not enough data to rank.")
    else:
        fig = px.bar(
            rank.sort_values("EcoScore"),
            x="EcoScore",
            y="Model",
            orientation="h",
            text=rank["EcoScore"].map(lambda v: f"{v:.1f}"),
            height=520,
        )
        fig.update_layout(xaxis_title="EcoScore", yaxis_title="", showlegend=False)
        fig.update_traces(textposition="outside", cliponaxis=False)
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("How EcoScore is computed"):
            st.write(
                "EcoScore = weighted average of normalized metrics (0–100).\n"
                "Quality contributes positively; Electricity, CO₂ and Time are inverted so higher is better.\n"
                f"Weights used → Quality {w[0]:.0%}, Wh {w[1]:.0%}, CO₂ {w[2]:.0%}, Time {w[3]:.0%}."
            )

# 2) Trade‑off Map – density heatmap + model anchors (distinct from bubble scatter)
with tabs[1]:
    st.subheader("Quality vs Electricity – 2D density + model anchors")
    base2d = data[["Model", "Answer quality", "Electricity consumption (Wh)"]].dropna()
    if base2d.empty:
        st.info("Not enough data to plot.")
    else:
        dens = px.density_heatmap(
            base2d,
            x="Electricity consumption (Wh)",
            y="Answer quality",
            nbinsx=nbins_x,
            nbinsy=nbins_y,
            height=520,
            color_continuous_scale="Viridis",
        )
        if log_wh:
            dens.update_xaxes(type="log")
        # overlay per‑model means as small anchors
        anchors = aggregate_by_model(data) if agg_models else base2d.groupby("Model", as_index=False).mean(
            numeric_only=True)
        dens.add_trace(
            go.Scatter(
                x=anchors["Electricity consumption (Wh)"],
                y=anchors["Answer quality"],
                mode="markers+text",
                text=anchors["Model"],
                textposition="top center",
                marker=dict(size=8, line=dict(width=0.5), opacity=0.85),
                name="Model mean",
            )
        )
        dens.update_layout(
            xaxis_title="Electricity (Wh)", yaxis_title="Answer quality", coloraxis_colorbar_title="density"
        )
        st.plotly_chart(dens, use_container_width=True)

# 3) Distributions – violin plots faceted by metric (new visual)
with tabs[2]:
    st.subheader("Metric distributions by model (violin)")
    long = data.melt(id_vars=["Model"], value_vars=ALL_METRICS, var_name="Metric", value_name="Value").dropna()
    if long.empty:
        st.info("Not enough data to plot.")
    else:
        fig = px.violin(
            long,
            y="Model",
            x="Value",
            color="Model",
            facet_col="Metric",
            facet_col_wrap=2,
            box=True,
            points=False,
            height=560,
        )
        if log_wh:
            fig.update_xaxes(type="log", matches=None, col=1, row=1)
        if log_co2:
            # find CO₂ facet by matching label text
            for a in fig.layout.annotations or []:
                if a.text and "CO2 emission (g)" in a.text:
                    fig.update_xaxes(type="log", matches=None, row=1, col=1)
                    break
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

# 4) ECDFs – distribution shape & percentiles at a glance (distinct visual)
with tabs[3]:
    st.subheader("Empirical CDFs for Time and Electricity")
    ecdf_long = data.melt(id_vars=["Model"], value_vars=["Inference timing (seconds)", "Electricity consumption (Wh)"],
                          var_name="Metric", value_name="Value").dropna()
    if ecdf_long.empty:
        st.info("Not enough data to plot.")
    else:
        fig = px.ecdf(ecdf_long, x="Value", color="Model", facet_row="Metric", height=560)
        if log_sec:
            fig.update_xaxes(type="log", row=1)
        if log_wh:
            fig.update_xaxes(type="log", row=2)
        fig.update_layout(showlegend=True)
        st.plotly_chart(fig, use_container_width=True)

# 5) Correlation Explorer – scatter‑matrix (splom) across metrics (new)
with tabs[4]:
    st.subheader("Scatter‑matrix across core metrics")
    splom_df = work[["Model"] + ALL_METRICS].dropna()
    if splom_df.empty:
        st.info("Not enough complete rows to plot.")
    else:
        fig = px.scatter_matrix(
            splom_df,
            dimensions=ALL_METRICS,
            color="Model",
            height=640,
        )
        # optional log axes per dimension
        if log_wh or log_co2 or log_sec:
            for i, dim in enumerate(ALL_METRICS):
                if (dim == "Electricity consumption (Wh)" and log_wh) or \
                        (dim == "CO2 emission (g)" and log_co2) or \
                        (dim == "Inference timing (seconds)" and log_sec):
                    fig.update_xaxes(type="log", col=i + 1, row=i + 1)
                    fig.update_yaxes(type="log", col=i + 1, row=i + 1)
        st.plotly_chart(fig, use_container_width=True)

# 6) Treemap – contribution of electricity or CO₂ by prompt→model (distinct)
with tabs[5]:
    st.subheader("Treemap of electricity and CO₂ by prompt → model")
    treetab = st.radio("Treemap metric", ["Electricity consumption (Wh)", "CO2 emission (g)"], horizontal=True)
    tree_df = data[["Prompt", "Model", treetab]].dropna()
    if tree_df.empty:
        st.info("Not enough data to plot.")
    else:
        fig = px.treemap(tree_df, path=["Prompt", "Model"], values=treetab, height=560)
        st.plotly_chart(fig, use_container_width=True)

# 7) Summary Heatmap – normalized (0–100), bigger is better (distinct vs styled table)
with tabs[6]:
    st.subheader("Normalized summary (0–100, higher is better)")
    heat = normalize_0_100(work[["Model"] + ALL_METRICS], ALL_METRICS, invert=GOOD_DOWN)
    heat = heat.set_index("Model")
    if heat.empty:
        st.info("Not enough data to plot.")
    else:
        fig = px.imshow(heat[ALL_METRICS], aspect="auto", color_continuous_scale="Blues", height=560)
        fig.update_layout(coloraxis_colorbar_title="score")
        st.plotly_chart(fig, use_container_width=True)

# -------------------- Download cleaned data --------------------
st.markdown("---")
clean_csv = data.to_csv(index=False).encode("utf-8")
st.download_button("Download cleaned dataset (CSV)", clean_csv, file_name="llm_ecobench_clean.csv", mime="text/csv")
st.caption("Use the weights to tune the EcoScore; visuals update live with filters and options in the sidebar.")
