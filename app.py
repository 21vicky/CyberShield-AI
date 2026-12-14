import os

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import altair as alt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

try:
    import psutil
except ImportError:
    psutil = None

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="CyberShield AI | Security Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Palette (taken from the reference dashboard)
BLUE = "#3b82f6"
RED = "#ef4444"
GREEN = "#22c55e"
ORANGE = "#f59e0b"
PURPLE = "#8b5cf6"
MUTED = "#8791a7"

# ==========================================================
# STYLES
# ==========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #080c14;
    color: #e6eaf2;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding: 1.6rem 2rem 2.5rem 2rem;
    max-width: 100%;
}

h1, h2, h3, h4 {
    color: #f1f5f9 !important;
    font-weight: 600 !important;
}

p, label, li {
    color: #c4cbda;
}

hr {
    border-color: #1b2438;
}

/* ---------- Sidebar ---------- */

[data-testid="stSidebar"] {
    background: #0a0f19;
    border-right: 1px solid #1b2438;
}

.brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 4px 4px 18px 4px;
}

.brand-name {
    font-size: 17px;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.2;
}

.brand-sub {
    font-size: 11px;
    color: #8791a7;
}

[data-testid="stSidebar"] [data-testid="stRadio"] > div {
    gap: 4px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    width: 100%;
    margin: 0;
    padding: 10px 12px;
    border-radius: 8px;
    cursor: pointer;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {
    display: none;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    margin: 0;
    font-size: 14px;
    font-weight: 500;
    color: #aab3c5;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #111a2b;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: #1e2f66;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p {
    color: #ffffff;
}

.side-status {
    background: #0d1320;
    border: 1px solid #1b2438;
    border-radius: 10px;
    padding: 12px 14px;
    margin-top: 28px;
}

.side-status .dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #22c55e;
    margin-right: 8px;
}

.side-status .title {
    font-size: 13px;
    font-weight: 600;
    color: #e6eaf2;
}

.side-status .meta {
    font-size: 12px;
    color: #8791a7;
    margin-top: 4px;
}

.side-version {
    text-align: center;
    font-size: 12px;
    color: #64708a;
    margin-top: 14px;
}

/* ---------- Page header ---------- */

.page-title {
    font-size: 24px;
    font-weight: 600;
    color: #f8fafc;
    margin: 0;
}

.page-sub {
    font-size: 13px;
    color: #8791a7;
    margin-top: 4px;
    margin-bottom: 18px;
}

.section-title {
    font-size: 18px;
    font-weight: 600;
    color: #f8fafc;
    margin: 28px 0 0 0;
}

.chip {
    display: inline-block;
    background: #0d1320;
    border: 1px solid #1b2438;
    border-radius: 999px;
    padding: 4px 12px;
    margin: 0 8px 14px 0;
    font-size: 12px;
    color: #aab3c5;
}

.chip b {
    color: #e6eaf2;
    font-weight: 600;
}

/* ---------- KPI cards ---------- */

.kpi {
    background: #0d1320;
    border: 1px solid #1b2438;
    border-radius: 12px;
    padding: 16px 18px;
    height: 132px;
}

.kpi-label {
    font-size: 13px;
    color: #aab3c5;
}

.kpi-value {
    font-size: 28px;
    font-weight: 700;
    color: #f8fafc;
    margin: 2px 0 6px 0;
}

.kpi-value-sm {
    font-size: 17px;
    line-height: 1.3;
    margin: 9px 0 11px 0;
    word-break: break-word;
}

.kpi-row {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 8px;
}

.kpi-note {
    font-size: 11px;
    color: #8791a7;
    text-align: right;
    line-height: 1.3;
}

.meter {
    flex: 1;
    height: 6px;
    background: #161f33;
    border-radius: 4px;
    overflow: hidden;
    align-self: center;
}

.meter-fill {
    height: 100%;
    border-radius: 4px;
}

/* ---------- Panels ---------- */

div[class*="st-key-card"] {
    background: #0d1320;
    border: 1px solid #1b2438;
    border-radius: 12px;
    padding: 18px 20px;
}

.card-title {
    font-size: 15px;
    font-weight: 600;
    color: #f1f5f9;
    margin-bottom: 6px;
}

.card-note {
    font-size: 12px;
    color: #8791a7;
}

.empty-step {
    display: flex;
    gap: 12px;
    padding: 10px 0;
    font-size: 13px;
    color: #c4cbda;
    border-top: 1px solid #141c2e;
}

.empty-step b {
    color: #f1f5f9;
    font-weight: 600;
}

/* ---------- Legend ---------- */

.lg {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 13px;
    color: #dbe1ec;
    padding: 9px 0;
}

.lg .dot {
    width: 10px;
    height: 10px;
    border-radius: 3px;
    flex-shrink: 0;
}

.lg .name {
    flex: 1;
}

.lg .val {
    color: #aab3c5;
    font-variant-numeric: tabular-nums;
}

/* ---------- Tables ---------- */

.tbl {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}

.tbl th {
    text-align: left;
    color: #8791a7;
    font-weight: 500;
    padding: 10px 8px;
    border-bottom: 1px solid #1b2438;
}

.tbl td {
    padding: 11px 8px;
    border-bottom: 1px solid #141c2e;
    color: #dbe1ec;
}

.tbl td.num {
    font-variant-numeric: tabular-nums;
}

.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 600;
}

.b-crit { background: #3a1519; color: #f87171; border: 1px solid #5b2026; }
.b-high { background: #3a1d14; color: #fb923c; border: 1px solid #5b3220; }
.b-med  { background: #3a2d0f; color: #fbbf24; border: 1px solid #5b4718; }
.b-low  { background: #10301c; color: #4ade80; border: 1px solid #1a4c2d; }

.act-flag { color: #f87171; font-weight: 500; }
.act-pass { color: #60a5fa; font-weight: 500; }

.ibar {
    height: 6px;
    min-width: 120px;
    background: #161f33;
    border-radius: 4px;
    overflow: hidden;
}

.ibar > div {
    height: 100%;
    border-radius: 4px;
    background: linear-gradient(90deg, #1d4ed8, #60a5fa);
}

.rank {
    color: #64708a;
    width: 28px;
}

/* ---------- Confusion matrix ---------- */

.cm {
    display: grid;
    grid-template-columns: 96px 1fr 1fr;
    gap: 8px;
    align-items: stretch;
}

.cm-h {
    font-size: 12px;
    color: #8791a7;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 4px;
}

.cm-c {
    border-radius: 10px;
    padding: 18px 10px;
    text-align: center;
}

.cm-c b {
    display: block;
    font-size: 24px;
    font-weight: 700;
    color: #f8fafc;
    font-variant-numeric: tabular-nums;
}

.cm-c span {
    font-size: 12px;
    color: #aab3c5;
}

.cm-tn { background: #10301c; border: 1px solid #1a4c2d; }
.cm-tp { background: #14264d; border: 1px solid #1e3a7a; }
.cm-fp { background: #3a2d0f; border: 1px solid #5b4718; }
.cm-fn { background: #3a1519; border: 1px solid #5b2026; }

/* ---------- Status bars ---------- */

.bar-row {
    margin-bottom: 16px;
}

.bar-top {
    display: flex;
    justify-content: space-between;
    font-size: 13px;
    color: #dbe1ec;
    margin-bottom: 6px;
}

.bar-track {
    height: 6px;
    background: #161f33;
    border-radius: 4px;
    overflow: hidden;
}

.bar-fill {
    height: 100%;
    border-radius: 4px;
}

.meta-row {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    font-size: 13px;
    color: #aab3c5;
    padding: 7px 0;
    border-top: 1px solid #141c2e;
}

.meta-row span:last-child {
    color: #e6eaf2;
    text-align: right;
    word-break: break-word;
}

/* ---------- Native widgets ---------- */

div[data-testid="stAlert"] {
    border-radius: 10px;
}

.stButton button, .stDownloadButton button {
    border-radius: 8px;
    font-weight: 600;
}

.stDownloadButton button {
    background: #2563eb;
    color: #ffffff;
    border: 0;
}

.stDownloadButton button:hover {
    background: #1d4ed8;
    color: #ffffff;
}

[data-testid="stFileUploaderDropzone"] {
    background: #0a0f19;
    border: 1px dashed #2c4a8f;
    border-radius: 10px;
}

[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] span {
    color: #8791a7;
}

[data-testid="stDataFrame"] {
    border: 1px solid #1b2438;
    border-radius: 10px;
}

.footer {
    color: #64708a;
    text-align: center;
    padding: 24px;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================================
# HELPERS
# ==========================================================

def html(markup):
    """Render HTML without markdown treating indented lines as code."""
    st.markdown(
        "".join(line.strip() for line in markup.splitlines()),
        unsafe_allow_html=True
    )


def page_header(title, subtitle):
    html(
        f'<div class="page-title">{title}</div>'
        f'<div class="page-sub">{subtitle}</div>'
    )


def section_title(title, subtitle=""):
    html(
        f'<div class="section-title">{title}</div>'
        f'<div class="page-sub">{subtitle}</div>'
    )


def card_title(text, note=None):
    extra = f'<div class="card-note">{note}</div>' if note else ""
    html(f'<div class="card-title">{text}</div>{extra}')


def sparkline(values, color, w=120, h=34):
    v = np.asarray(values, dtype=float)

    if len(v) == 0:
        v = np.array([0.0, 0.0])
    elif len(v) == 1:
        v = np.array([v[0], v[0]])

    lo, hi = v.min(), v.max()
    xs = np.linspace(2, w - 2, len(v))

    if hi > lo:
        ys = (h - 3) - (v - lo) / (hi - lo) * (h - 6)
    else:
        ys = np.full(len(v), h / 2)

    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))

    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        f'<polyline points="{points}" fill="none" stroke="{color}" '
        f'stroke-width="1.6" stroke-linejoin="round" '
        f'stroke-linecap="round"/></svg>'
    )


def kpi(label, value, series, color, note):
    value = str(value)
    value_class = "kpi-value kpi-value-sm" if len(value) > 11 else "kpi-value"

    return (
        '<div class="kpi">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="{value_class}">{value}</div>'
        '<div class="kpi-row">'
        f'{sparkline(series, color)}'
        f'<div class="kpi-note">{note}</div>'
        '</div></div>'
    )


def meter_card(label, value, pct, color, note=""):
    pct = max(0, min(100, pct))

    return (
        '<div class="kpi">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        '<div class="kpi-row">'
        '<div class="meter">'
        f'<div class="meter-fill" style="width:{pct:.1f}%;'
        f'background:{color}"></div></div>'
        f'<div class="kpi-note">{note}</div>'
        '</div></div>'
    )


def bar(label, pct, color):
    pct = max(0, min(100, pct))
    return (
        '<div class="bar-row">'
        f'<div class="bar-top"><span>{label}</span>'
        f'<span>{pct:.0f}%</span></div>'
        '<div class="bar-track">'
        f'<div class="bar-fill" style="width:{pct:.0f}%;'
        f'background:{color}"></div></div></div>'
    )


def legend_item(color, name, count, pct):
    return (
        '<div class="lg">'
        f'<span class="dot" style="background:{color}"></span>'
        f'<span class="name">{name}</span>'
        f'<span class="val">{pct:.1f}% ({count:,})</span></div>'
    )


def meta_rows(pairs):
    return "".join(
        f'<div class="meta-row"><span>{k}</span><span>{v}</span></div>'
        for k, v in pairs
    )


def severity(prediction, confidence):
    if prediction != "DDoS":
        return "Normal"
    if confidence >= 95:
        return "Critical"
    if confidence >= 80:
        return "High"
    return "Medium"


SEVERITY_CLASS = {
    "Critical": "b-crit",
    "High": "b-high",
    "Medium": "b-med",
    "Normal": "b-low"
}


def alerts_table(rows):
    """rows: DataFrame with Flow, Prediction, Confidence, Severity, Action."""

    has_actual = "Actual" in rows.columns

    head = (
        "<tr><th>Flow</th><th>Prediction</th><th>Confidence</th>"
        + ("<th>Actual label</th>" if has_actual else "")
        + "<th>Severity</th><th>Action</th></tr>"
    )

    body = ""

    for r in rows.to_dict("records"):

        act_class = "act-flag" if r["Action"] == "Flagged" else "act-pass"

        body += (
            f"<tr><td>{r['Flow']}</td>"
            f"<td>{r['Prediction']}</td>"
            f"<td class='num'>{r['Confidence']:.2f}%</td>"
            + (f"<td>{r['Actual']}</td>" if has_actual else "")
            + f'<td><span class="badge {SEVERITY_CLASS[r["Severity"]]}">'
            f'{r["Severity"]}</span></td>'
            f'<td class="{act_class}">{r["Action"]}</td></tr>'
        )

    return (
        f'<table class="tbl"><thead>{head}</thead>'
        f'<tbody>{body}</tbody></table>'
    )


def confusion_grid(tn, fp, fn, tp):
    return (
        '<div class="cm">'
        '<div class="cm-h"></div>'
        '<div class="cm-h">Predicted BENIGN</div>'
        '<div class="cm-h">Predicted DDoS</div>'
        '<div class="cm-h">Actual BENIGN</div>'
        f'<div class="cm-c cm-tn"><b>{tn:,}</b><span>True negatives</span></div>'
        f'<div class="cm-c cm-fp"><b>{fp:,}</b><span>False positives</span></div>'
        '<div class="cm-h">Actual DDoS</div>'
        f'<div class="cm-c cm-fn"><b>{fn:,}</b><span>False negatives</span></div>'
        f'<div class="cm-c cm-tp"><b>{tp:,}</b><span>True positives</span></div>'
        '</div>'
    )


def report_table(report):
    rows = ""

    for key in ["BENIGN", "DDoS", "macro avg", "weighted avg"]:

        r = report[key]

        rows += (
            f"<tr><td>{key}</td>"
            f"<td class='num'>{r['precision'] * 100:.2f}%</td>"
            f"<td class='num'>{r['recall'] * 100:.2f}%</td>"
            f"<td class='num'>{r['f1-score'] * 100:.2f}%</td>"
            f"<td class='num'>{int(r['support']):,}</td></tr>"
        )

    return (
        '<table class="tbl"><thead><tr><th>Class</th><th>Precision</th>'
        '<th>Recall</th><th>F1-score</th><th>Support</th></tr></thead>'
        f'<tbody>{rows}</tbody></table>'
    )


def style_chart(chart):
    return (
        chart
        .configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor=MUTED,
            titleColor=MUTED,
            gridColor="#161f33",
            domainColor="#1b2438",
            tickColor="#1b2438",
            labelFont="Inter",
            titleFont="Inter"
        )
        .configure_legend(
            labelColor="#c4cbda",
            labelFont="Inter",
            orient="top"
        )
    )


def traffic_line_chart(benign_chunks, ddos_chunks, x_title, height=290):
    bins = len(ddos_chunks)

    traffic = pd.DataFrame({
        "Position": np.tile(np.linspace(100 / bins, 100, bins), 2),
        "Class": ["BENIGN"] * bins + ["DDoS"] * bins,
        "Flows": np.concatenate([benign_chunks, ddos_chunks])
    })

    line = (
        alt.Chart(traffic)
        .mark_line(point=alt.OverlayMarkDef(size=36), strokeWidth=2)
        .encode(
            x=alt.X("Position:Q", title=x_title),
            y=alt.Y("Flows:Q", title="Flows"),
            color=alt.Color(
                "Class:N",
                scale=alt.Scale(
                    domain=["BENIGN", "DDoS"],
                    range=[BLUE, RED]
                ),
                legend=alt.Legend(title=None)
            ),
            tooltip=["Class", "Position", "Flows"]
        )
        .properties(height=height)
    )

    return style_chart(line)


def donut_chart(benign, attacks, center_label):
    total = benign + attacks

    donut_df = pd.DataFrame({
        "Class": ["BENIGN", "DDoS"],
        "Flows": [benign, attacks]
    })

    arc = (
        alt.Chart(donut_df)
        .mark_arc(
            innerRadius=62,
            outerRadius=90,
            stroke="#0d1320",
            strokeWidth=2
        )
        .encode(
            theta="Flows:Q",
            color=alt.Color(
                "Class:N",
                scale=alt.Scale(
                    domain=["BENIGN", "DDoS"],
                    range=[BLUE, RED]
                ),
                legend=None
            ),
            tooltip=["Class", "Flows"]
        )
    )

    center_value = (
        alt.Chart(pd.DataFrame({"t": [f"{total:,}"]}))
        .mark_text(fontSize=22, fontWeight=700, color="#f8fafc", dy=-6)
        .encode(text="t:N")
    )

    center_text = (
        alt.Chart(pd.DataFrame({"t": [center_label]}))
        .mark_text(fontSize=11, color=MUTED, dy=14)
        .encode(text="t:N")
    )

    return style_chart(
        (arc + center_value + center_text).properties(height=220)
    )


# ==========================================================
# MODEL AND DATA LOADING
# ==========================================================

@st.cache_resource
def load_model():
    return joblib.load("models/cybershield_model.joblib")


@st.cache_data
def load_dataset():
    data = pd.read_csv(
        "data/processed_traffic.csv",
        low_memory=False
    )
    data.columns = data.columns.str.strip()
    data["Label"] = data["Label"].astype(str).str.strip()
    return data


try:
    bundle = load_model()

    model = bundle["model"]
    feature_names = bundle["feature_names"]

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


@st.cache_data
def dataset_stats(bins=40):
    data = load_dataset()

    labels = data["Label"].to_numpy()
    is_ddos = (labels == "DDoS").astype(int)
    is_benign = (labels == "BENIGN").astype(int)

    ddos_parts = np.array_split(is_ddos, bins)
    benign_parts = np.array_split(is_benign, bins)

    return {
        "total": len(data),
        "benign": int(is_benign.sum()),
        "ddos": int(is_ddos.sum()),
        "ddos_chunks": np.array([p.sum() for p in ddos_parts]),
        "benign_chunks": np.array([p.sum() for p in benign_parts]),
        "sizes": np.array([len(p) for p in ddos_parts])
    }


@st.cache_data
def recent_detections():
    """Run the model on a small fixed sample from the dataset."""

    data = load_dataset()

    parts = []

    for label, n in (("DDoS", 4), ("BENIGN", 3)):
        subset = data[data["Label"] == label]
        if len(subset):
            parts.append(subset.sample(min(n, len(subset)), random_state=7))

    if not parts:
        return pd.DataFrame()

    sample = pd.concat(parts)

    X = (
        sample[feature_names]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    if X.empty:
        return pd.DataFrame()

    predictions = pd.Series(model.predict(X), index=X.index).map(
        {0: "BENIGN", 1: "DDoS"}
    )
    confidence = model.predict_proba(X).max(axis=1) * 100

    out = pd.DataFrame({
        "Flow": [f"#{i}" for i in X.index],
        "Prediction": predictions.to_numpy(),
        "Confidence": confidence.round(2),
        "Actual": sample.loc[X.index, "Label"].to_numpy()
    })

    out["Severity"] = [
        severity(p, c) for p, c in zip(out["Prediction"], out["Confidence"])
    ]
    out["Action"] = np.where(out["Prediction"] == "DDoS", "Flagged", "Passed")

    return out.sort_values(
        ["Prediction", "Confidence"],
        ascending=[False, False]
    ).reset_index(drop=True)


@st.cache_data
def tree_stats(max_trees=200):
    """Depth and node count of the individual trees in the forest."""

    try:
        trees = list(getattr(model, "estimators_", []))[:max_trees]

        depths = np.array([t.get_depth() for t in trees])
        nodes = np.array([t.tree_.node_count for t in trees])

        return depths, nodes

    except Exception:
        return np.array([]), np.array([])


# ==========================================================
# SIDEBAR
# ==========================================================

NAV = {
    "Dashboard": ":material/dashboard:",
    "Threat Detection": ":material/radar:",
    "Model Insights": ":material/psychology:",
    "About": ":material/info:"
}

with st.sidebar:

    html("""
    <div class="brand">
        <svg width="34" height="34" viewBox="0 0 24 24" fill="none">
            <path d="M12 2 4 5.5v6c0 5 3.4 8.7 8 10.5 4.6-1.8 8-5.5 8-10.5v-6L12 2Z"
                  fill="#2447a8" stroke="#6d8cf0" stroke-width="1.4"/>
            <path d="m8.8 12.2 2.4 2.4 4.2-4.6" stroke="#ffffff"
                  stroke-width="1.8" stroke-linecap="round"
                  stroke-linejoin="round"/>
        </svg>
        <div>
            <div class="brand-name">CyberShield AI</div>
            <div class="brand-sub">Network intrusion detection</div>
        </div>
    </div>
    """)

    page = st.radio(
        "Select Module",
        list(NAV),
        format_func=lambda p: f"{NAV[p]} {p}",
        label_visibility="collapsed"
    )

    html(f"""
    <div class="side-status">
        <div class="title"><span class="dot"></span>Model online</div>
        <div class="meta">Random Forest, {len(feature_names)} features</div>
        <div class="meta">Classes: BENIGN / DDoS</div>
    </div>
    <div class="side-version">Version 2.0</div>
    """)


# ==========================================================
# DASHBOARD
# ==========================================================

if page == "Dashboard":

    try:
        stats = dataset_stats()
    except Exception as e:
        st.error(f"Dataset loading failed: {e}")
        st.stop()

    total_records = stats["total"]
    benign = stats["benign"]
    attacks = stats["ddos"]
    attack_rate = attacks / total_records * 100 if total_records else 0

    summary_csv = pd.DataFrame({
        "Metric": [
            "Total flows", "BENIGN flows", "DDoS flows",
            "DDoS share (%)", "Model features"
        ],
        "Value": [
            total_records, benign, attacks,
            round(attack_rate, 2), len(feature_names)
        ]
    }).to_csv(index=False).encode("utf-8")

    head_left, head_right = st.columns([4, 1], vertical_alignment="center")

    with head_left:
        page_header(
            "Network Intrusion Detection System",
            "Offline analysis of the cleaned CIC-IDS2017 dataset. "
            "These figures are not live network traffic."
        )

    with head_right:
        st.download_button(
            "Export Report",
            data=summary_csv,
            file_name="cybershield_dashboard_summary.csv",
            mime="text/csv",
            use_container_width=True
        )

    # ----- KPI row -----

    bins = len(stats["ddos_chunks"])
    sizes = np.maximum(stats["sizes"], 1)
    share_series = stats["ddos_chunks"] / sizes * 100
    cumulative = np.cumsum(stats["sizes"])

    if hasattr(model, "feature_importances_"):
        importance_curve = np.sort(model.feature_importances_)[::-1][:20]
    else:
        importance_curve = np.zeros(2)

    n_trees = getattr(model, "n_estimators", "n/a")

    k1, k2, k3, k4, k5 = st.columns(5)

    k1.markdown(
        kpi("Total Flows", f"{total_records:,}", cumulative, BLUE,
            "records in dataset"),
        unsafe_allow_html=True
    )
    k2.markdown(
        kpi("DDoS Flows", f"{attacks:,}", stats["ddos_chunks"], RED,
            "per dataset segment"),
        unsafe_allow_html=True
    )
    k3.markdown(
        kpi("Benign Flows", f"{benign:,}", stats["benign_chunks"], GREEN,
            "per dataset segment"),
        unsafe_allow_html=True
    )
    k4.markdown(
        kpi("DDoS Share", f"{attack_rate:.2f}%", share_series, PURPLE,
            "per dataset segment"),
        unsafe_allow_html=True
    )
    k5.markdown(
        kpi("Model Features", f"{len(feature_names)}", importance_curve,
            BLUE, f"importance curve, {n_trees} trees"),
        unsafe_allow_html=True
    )

    st.write("")

    # ----- Traffic overview + class breakdown -----

    col_traffic, col_donut = st.columns([1.9, 1])

    with col_traffic:

        with st.container(key="card_traffic"):

            card_title(
                "Traffic Overview",
                f"Flows per segment, dataset split into {bins} equal parts"
            )

            st.altair_chart(
                traffic_line_chart(
                    stats["benign_chunks"],
                    stats["ddos_chunks"],
                    "Position in dataset (%)"
                )
            )

    with col_donut:

        with st.container(key="card_donut"):

            card_title("Traffic Classes", "Share of all flows in the dataset")

            if total_records > 0:

                st.altair_chart(
                    donut_chart(benign, attacks, "Total flows")
                )

                html(
                    legend_item(
                        BLUE, "BENIGN", benign,
                        benign / total_records * 100
                    )
                    + legend_item(
                        RED, "DDoS", attacks,
                        attacks / total_records * 100
                    )
                )

            else:
                st.info("The dataset has no records.")

    st.write("")

    # ----- Recent detections + system status -----

    col_alerts, col_status = st.columns([1.9, 1])

    with col_alerts:

        with st.container(key="card_alerts"):

            card_title(
                "Recent Detections",
                "Model predictions on a fixed sample of dataset flows"
            )

            try:
                sample = recent_detections()

                if sample.empty:
                    st.info("No valid flows were available to score.")
                else:
                    html(alerts_table(sample))

            except Exception as e:
                st.warning(f"Could not score a sample: {e}")

    with col_status:

        with st.container(key="card_status"):

            card_title("System Status", "Machine running this app")

            if psutil is not None:

                try:
                    cpu = psutil.cpu_percent(interval=0.2)
                    mem = psutil.virtual_memory().percent
                    disk = psutil.disk_usage(
                        os.path.abspath(os.sep)
                    ).percent

                    html(
                        bar("CPU Usage", cpu, BLUE)
                        + bar("Memory Usage", mem, PURPLE)
                        + bar("Disk Usage", disk, ORANGE)
                    )

                except Exception:
                    st.caption("Host statistics are unavailable.")

            else:
                st.caption(
                    "Run `pip install psutil` to show CPU, memory "
                    "and disk usage here."
                )

            html(meta_rows([
                ("Algorithm", "Random Forest"),
                ("Trees", n_trees),
                ("Input features", len(feature_names))
            ]))


# ==========================================================
# THREAT DETECTION
# ==========================================================

elif page == "Threat Detection":

    page_header(
        "Threat Detection",
        "Upload network flow records, classify them with the Random "
        "Forest model, and review the alerts."
    )

    with st.container(key="card_upload"):

        card_title(
            "Upload traffic file",
            "CSV in CIC-IDS2017 format. A Label column is optional."
        )

        uploaded_file = st.file_uploader(
            "Upload Network Traffic CSV",
            type=["csv"],
            label_visibility="collapsed",
            help="CSV must contain all 78 trained model features."
        )

    st.write("")

    if uploaded_file is None:

        with st.container(key="card_empty"):

            card_title("How it works")

            html(f"""
            <div class="empty-step"><div><b>1. Upload.</b> Choose a CSV
            that contains all {len(feature_names)} features the model
            was trained on.</div></div>
            <div class="empty-step"><div><b>2. Analyze.</b> Each flow is
            classified as BENIGN or DDoS with a confidence score and a
            severity level.</div></div>
            <div class="empty-step"><div><b>3. Review.</b> See the
            detection timeline, the highest-confidence alerts and, if the
            file has a Label column, accuracy against the actual
            labels.</div></div>
            """)

    else:

        try:

            input_df = pd.read_csv(
                uploaded_file,
                low_memory=False
            )

            input_df.columns = input_df.columns.str.strip()

            missing_columns = [
                col for col in feature_names
                if col not in input_df.columns
            ]

            if missing_columns:

                st.error(
                    f"Missing {len(missing_columns)} required features."
                )

                st.write(missing_columns)

                st.stop()

            # Prepare input
            X = input_df[feature_names].copy()

            for col in feature_names:

                X[col] = pd.to_numeric(
                    X[col],
                    errors="coerce"
                )

            X = X.replace(
                [np.inf, -np.inf],
                np.nan
            )

            valid_mask = X.notna().all(axis=1)

            X_valid = X.loc[valid_mask]

            invalid_count = int((~valid_mask).sum())

            if X_valid.empty:

                st.error(
                    "No valid numerical network traffic records found."
                )

                st.stop()

            # Resource protection
            MAX_RECORDS = 50000

            total_valid = len(X_valid)

            if total_valid > MAX_RECORDS:

                st.warning(
                    "Large upload detected. "
                    "Analyzing the first 50,000 valid records."
                )

                X_valid = X_valid.iloc[:MAX_RECORDS]

            # Model predictions
            with st.spinner(
                "Analyzing network traffic using Random Forest..."
            ):

                predictions = model.predict(X_valid)

                probabilities = model.predict_proba(X_valid)

            prediction_series = pd.Series(
                predictions,
                index=X_valid.index
            )

            # Create results
            results = input_df.loc[
                X_valid.index
            ].copy()

            results["Prediction"] = prediction_series.map({
                0: "BENIGN",
                1: "DDoS"
            })

            results["Confidence"] = (
                probabilities.max(axis=1) * 100
            ).round(2)

            is_ddos = results["Prediction"] == "DDoS"
            conf = results["Confidence"]

            results["Severity"] = np.select(
                [is_ddos & (conf >= 95), is_ddos & (conf >= 80), is_ddos],
                ["Critical", "High", "Medium"],
                default="Normal"
            )

            total_results = len(results)

            benign_count = int(
                (results["Prediction"] == "BENIGN").sum()
            )

            attack_count = int(
                (results["Prediction"] == "DDoS").sum()
            )

            critical_count = int((results["Severity"] == "Critical").sum())
            high_count = int((results["Severity"] == "High").sum())
            medium_count = int((results["Severity"] == "Medium").sum())

            avg_conf = float(conf.mean())

            # Series for sparklines and the timeline
            bins = int(min(30, total_results))

            ddos_arr = is_ddos.to_numpy().astype(int)
            crit_arr = (results["Severity"] == "Critical").to_numpy().astype(int)

            ddos_chunks = np.array(
                [p.sum() for p in np.array_split(ddos_arr, bins)]
            )
            chunk_sizes = np.array(
                [len(p) for p in np.array_split(ddos_arr, bins)]
            )
            benign_chunks = chunk_sizes - ddos_chunks
            crit_chunks = np.array(
                [p.sum() for p in np.array_split(crit_arr, bins)]
            )
            conf_chunks = np.array(
                [p.mean() for p in np.array_split(conf.to_numpy(), bins)]
            )

            # File summary
            html(
                f'<span class="chip">File <b>{uploaded_file.name}</b></span>'
                f'<span class="chip">Rows <b>{len(input_df):,}</b></span>'
                f'<span class="chip">Columns <b>{len(input_df.columns)}</b></span>'
                f'<span class="chip">Invalid rows <b>{invalid_count:,}</b></span>'
            )

            # ----- KPI row -----

            k1, k2, k3, k4, k5 = st.columns(5)

            k1.markdown(
                kpi("Analyzed Records", f"{total_results:,}",
                    np.cumsum(chunk_sizes), BLUE, "valid flows scored"),
                unsafe_allow_html=True
            )
            k2.markdown(
                kpi("Normal Traffic", f"{benign_count:,}",
                    benign_chunks, GREEN, "classified BENIGN"),
                unsafe_allow_html=True
            )
            k3.markdown(
                kpi("DDoS Detected", f"{attack_count:,}",
                    ddos_chunks, RED, "classified DDoS"),
                unsafe_allow_html=True
            )
            k4.markdown(
                kpi("Critical Alerts", f"{critical_count:,}",
                    crit_chunks, ORANGE, "DDoS at 95%+ confidence"),
                unsafe_allow_html=True
            )
            k5.markdown(
                kpi("Avg Confidence", f"{avg_conf:.2f}%",
                    conf_chunks, PURPLE, "across all flows"),
                unsafe_allow_html=True
            )

            st.write("")

            # ----- Timeline + split -----

            col_timeline, col_split = st.columns([1.9, 1])

            with col_timeline:

                with st.container(key="card_timeline"):

                    card_title(
                        "Detection Timeline",
                        f"Flows per segment, file split into {bins} parts"
                    )

                    st.altair_chart(
                        traffic_line_chart(
                            benign_chunks,
                            ddos_chunks,
                            "Position in file (%)"
                        )
                    )

            with col_split:

                with st.container(key="card_split"):

                    card_title("Prediction Split", "Share of analyzed flows")

                    st.altair_chart(
                        donut_chart(benign_count, attack_count, "Analyzed")
                    )

                    html(
                        legend_item(
                            BLUE, "BENIGN", benign_count,
                            benign_count / total_results * 100
                        )
                        + legend_item(
                            RED, "DDoS", attack_count,
                            attack_count / total_results * 100
                        )
                    )

            st.write("")

            # ----- Alerts + severity -----

            col_alerts, col_severity = st.columns([1.9, 1])

            with col_alerts:

                with st.container(key="card_top_alerts"):

                    card_title(
                        "Top DDoS Detections",
                        "Highest-confidence flows classified as DDoS"
                    )

                    if attack_count > 0:

                        top = (
                            results[is_ddos]
                            .sort_values("Confidence", ascending=False)
                            .head(8)
                        )

                        top_rows = pd.DataFrame({
                            "Flow": [f"#{i}" for i in top.index],
                            "Prediction": top["Prediction"].to_numpy(),
                            "Confidence": top["Confidence"].to_numpy(),
                            "Severity": top["Severity"].to_numpy(),
                            "Action": "Flagged"
                        })

                        html(alerts_table(top_rows))

                    else:

                        st.success(
                            "No DDoS traffic was classified in the "
                            "analyzed records."
                        )

            with col_severity:

                with st.container(key="card_severity"):

                    card_title(
                        "Severity Breakdown",
                        "Share of DDoS detections by confidence"
                    )

                    if attack_count > 0:

                        html(
                            bar(
                                f"Critical ({critical_count:,})",
                                critical_count / attack_count * 100, RED
                            )
                            + bar(
                                f"High ({high_count:,})",
                                high_count / attack_count * 100, ORANGE
                            )
                            + bar(
                                f"Medium ({medium_count:,})",
                                medium_count / attack_count * 100, "#fbbf24"
                            )
                        )

                    else:
                        st.caption("No DDoS detections to grade.")

                    html(meta_rows([
                        ("Lowest confidence", f"{conf.min():.2f}%"),
                        ("Average confidence", f"{avg_conf:.2f}%"),
                        ("Highest confidence", f"{conf.max():.2f}%")
                    ]))

            # ==================================================
            # ACTUAL VS PREDICTED VALIDATION
            # ==================================================

            section_title(
                "Actual vs Predicted Validation",
                "Compares model predictions with the Label column "
                "from your file."
            )

            if "Label" in results.columns:

                actual = (
                    results["Label"]
                    .astype(str)
                    .str.strip()
                    .str.upper()
                    .map({
                        "BENIGN": 0,
                        "DDOS": 1
                    })
                )

                predicted = results["Prediction"].map({
                    "BENIGN": 0,
                    "DDoS": 1
                })

                label_mask = actual.notna()

                if label_mask.any():

                    y_true = actual[label_mask].astype(int)

                    y_pred = predicted[label_mask].astype(int)

                    accuracy = accuracy_score(y_true, y_pred)

                    precision = precision_score(
                        y_true, y_pred, zero_division=0
                    )

                    recall = recall_score(
                        y_true, y_pred, zero_division=0
                    )

                    f1 = f1_score(
                        y_true, y_pred, zero_division=0
                    )

                    v1, v2, v3, v4 = st.columns(4)

                    v1.markdown(
                        meter_card("Accuracy", f"{accuracy * 100:.2f}%",
                                   accuracy * 100, GREEN),
                        unsafe_allow_html=True
                    )
                    v2.markdown(
                        meter_card("DDoS Precision", f"{precision * 100:.2f}%",
                                   precision * 100, BLUE),
                        unsafe_allow_html=True
                    )
                    v3.markdown(
                        meter_card("DDoS Recall", f"{recall * 100:.2f}%",
                                   recall * 100, PURPLE),
                        unsafe_allow_html=True
                    )
                    v4.markdown(
                        meter_card("DDoS F1-Score", f"{f1 * 100:.2f}%",
                                   f1 * 100, ORANGE),
                        unsafe_allow_html=True
                    )

                    st.write("")

                    cm = confusion_matrix(
                        y_true,
                        y_pred,
                        labels=[0, 1]
                    )

                    tn, fp, fn, tp = cm.ravel()

                    report = classification_report(
                        y_true,
                        y_pred,
                        labels=[0, 1],
                        target_names=["BENIGN", "DDoS"],
                        output_dict=True,
                        zero_division=0
                    )

                    col_cm, col_report = st.columns([1, 1.2])

                    with col_cm:

                        with st.container(key="card_cm"):

                            card_title(
                                "Confusion Matrix",
                                "Rows are actual labels, columns are "
                                "model predictions"
                            )

                            html(confusion_grid(tn, fp, fn, tp))

                    with col_report:

                        with st.container(key="card_report"):

                            card_title(
                                "Classification Report",
                                f"Based on {len(y_true):,} records with "
                                "recognized labels"
                            )

                            html(report_table(report))

                    if (~label_mask).any():

                        st.warning(
                            f"{int((~label_mask).sum()):,} records "
                            "had unrecognized actual labels and were "
                            "excluded from validation."
                        )

                    st.info(
                        "If this upload comes from the dataset used for "
                        "training, these metrics are not independent "
                        "generalization results."
                    )

                else:

                    st.warning(
                        "No recognized BENIGN or DDoS actual labels found."
                    )

            else:

                st.info(
                    "No original Label column found. "
                    "Predictions are available, but actual-vs-predicted "
                    "validation cannot be performed."
                )

            st.write("")

            # ----- Prediction details + download -----

            with st.container(key="card_details"):

                card_title(
                    "Prediction Details",
                    "First 20 analyzed flows. The full list is in the report."
                )

                head_rows = results.head(20)

                detail_rows = pd.DataFrame({
                    "Flow": [f"#{i}" for i in head_rows.index],
                    "Prediction": head_rows["Prediction"].to_numpy(),
                    "Confidence": head_rows["Confidence"].to_numpy(),
                    "Severity": head_rows["Severity"].to_numpy(),
                    "Action": np.where(
                        head_rows["Prediction"] == "DDoS",
                        "Flagged", "Passed"
                    )
                })

                html(alerts_table(detail_rows))

            st.write("")

            csv_data = results.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Detection Report",
                data=csv_data,
                file_name="cybershield_detection_report.csv",
                mime="text/csv",
                use_container_width=True
            )

            if invalid_count > 0:

                st.info(
                    f"{invalid_count:,} invalid rows were skipped "
                    "from the uploaded file."
                )

            if total_valid > MAX_RECORDS:

                st.info(
                    f"{total_valid - MAX_RECORDS:,} additional valid "
                    "records were not analyzed because of the "
                    "50,000-record processing limit."
                )

        except Exception as e:

            st.error(
                f"Threat detection failed: {e}"
            )


# ==========================================================
# MODEL INSIGHTS
# ==========================================================

elif page == "Model Insights":

    page_header(
        "Model Insights",
        "How the Random Forest is built and which features drive its "
        "decisions."
    )

    n_trees = getattr(model, "n_estimators", "n/a")

    depths, nodes = tree_stats()

    has_importance = hasattr(model, "feature_importances_")

    if has_importance:

        importance = pd.Series(
            model.feature_importances_,
            index=feature_names
        ).sort_values(ascending=False)

        share = importance / importance.sum() * 100
        cumulative_share = share.cumsum()

        n_for_80 = int((cumulative_share < 80).sum() + 1)

        top_name = str(importance.index[0])
        top_share = float(share.iloc[0])

        curve = importance.head(20).to_numpy()

    else:
        curve = np.zeros(2)

    # ----- KPI row -----

    k1, k2, k3, k4, k5 = st.columns(5)

    k1.markdown(
        kpi("Algorithm", "Random Forest", curve, BLUE,
            "ensemble of decision trees"),
        unsafe_allow_html=True
    )
    k2.markdown(
        kpi("Trees", f"{n_trees}", nodes[:40] if len(nodes) else [0, 0],
            GREEN, "nodes per tree"),
        unsafe_allow_html=True
    )
    k3.markdown(
        kpi("Input Features", f"{len(feature_names)}", curve, PURPLE,
            "importance curve"),
        unsafe_allow_html=True
    )
    k4.markdown(
        kpi("Average Tree Depth",
            f"{depths.mean():.1f}" if len(depths) else "n/a",
            depths[:40] if len(depths) else [0, 0], ORANGE,
            f"deepest: {int(depths.max())}" if len(depths) else ""),
        unsafe_allow_html=True
    )
    k5.markdown(
        kpi("Most Important Feature",
            top_name if has_importance else "n/a",
            curve, RED,
            f"{top_share:.1f}% of importance" if has_importance else ""),
        unsafe_allow_html=True
    )

    st.write("")

    if has_importance:

        # ----- Feature chart + concentration -----

        col_chart, col_curve = st.columns([1.5, 1])

        with col_chart:

            with st.container(key="card_importance_chart"):

                card_title(
                    "Top 15 Features",
                    "Share of the forest's total split importance"
                )

                top_df = pd.DataFrame({
                    "Feature": share.head(15).index,
                    "Importance (%)": share.head(15).round(3).to_numpy()
                })

                bars = (
                    alt.Chart(top_df)
                    .mark_bar(cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("Importance (%):Q", title="Importance (%)"),
                        y=alt.Y(
                            "Feature:N",
                            sort="-x",
                            title=None,
                            axis=alt.Axis(labelLimit=260)
                        ),
                        color=alt.Color(
                            "Importance (%):Q",
                            scale=alt.Scale(range=["#1e3a8a", "#60a5fa"]),
                            legend=None
                        ),
                        tooltip=["Feature", "Importance (%)"]
                    )
                    .properties(height=430)
                )

                st.altair_chart(style_chart(bars))

        with col_curve:

            with st.container(key="card_concentration"):

                card_title(
                    "Importance Concentration",
                    "Cumulative importance, features ranked high to low"
                )

                curve_df = pd.DataFrame({
                    "Rank": np.arange(1, len(cumulative_share) + 1),
                    "Cumulative (%)": cumulative_share.round(2).to_numpy()
                })

                area = (
                    alt.Chart(curve_df)
                    .mark_area(
                        color=BLUE,
                        opacity=0.18,
                        line={"color": BLUE, "strokeWidth": 2}
                    )
                    .encode(
                        x=alt.X("Rank:Q", title="Feature rank"),
                        y=alt.Y(
                            "Cumulative (%):Q",
                            scale=alt.Scale(domain=[0, 100]),
                            title="Cumulative importance (%)"
                        ),
                        tooltip=["Rank", "Cumulative (%)"]
                    )
                )

                rule = (
                    alt.Chart(pd.DataFrame({"y": [80]}))
                    .mark_rule(color=ORANGE, strokeDash=[5, 4])
                    .encode(y="y:Q")
                )

                st.altair_chart(
                    style_chart((area + rule).properties(height=250))
                )

                html(
                    f'<div class="card-note" style="margin-top:8px">'
                    f'{n_for_80} of {len(feature_names)} features account '
                    f'for 80% of the total importance (dashed line).</div>'
                )

        st.write("")

        # ----- Ranking table + configuration -----

        col_table, col_config = st.columns([1.5, 1])

        with col_table:

            with st.container(key="card_importance_table"):

                card_title(
                    "Feature Ranking",
                    "The 15 features with the highest importance"
                )

                max_share = float(share.iloc[0]) or 1.0

                body = ""

                for rank, (name, value) in enumerate(
                    share.head(15).items(), start=1
                ):
                    body += (
                        f'<tr><td class="rank">{rank}</td>'
                        f'<td>{name}</td>'
                        f'<td><div class="ibar"><div style="width:'
                        f'{value / max_share * 100:.1f}%"></div></div></td>'
                        f'<td class="num">{value:.2f}%</td></tr>'
                    )

                html(
                    '<table class="tbl"><thead><tr><th>#</th>'
                    '<th>Feature</th><th>Relative weight</th>'
                    '<th>Importance</th></tr></thead>'
                    f'<tbody>{body}</tbody></table>'
                )

        with col_config:

            with st.container(key="card_config"):

                card_title(
                    "Model Configuration",
                    "Settings stored in the trained model"
                )

                pairs = [
                    ("Classes", "BENIGN / DDoS"),
                    ("Trees", n_trees)
                ]

                try:
                    params = model.get_params()

                    for key in [
                        "criterion", "max_depth", "max_features",
                        "min_samples_split", "min_samples_leaf",
                        "bootstrap", "class_weight", "random_state"
                    ]:
                        if key in params:
                            pairs.append((key, str(params[key])))

                except Exception:
                    pass

                html(meta_rows(pairs))

    else:

        st.warning(
            "Feature importance is not available for this model."
        )

    st.write("")

    st.info(
        "Feature importance shows how much each feature contributes to "
        "the Random Forest's split decisions. It does not prove "
        "causation or explain individual predictions."
    )


# ==========================================================
# ABOUT
# ==========================================================

elif page == "About":

    page_header(
        "About CyberShield AI",
        "AI-powered network intrusion detection."
    )

    with st.container(key="card_about"):

        st.markdown("""
## Project Overview

CyberShield AI is a machine-learning-based network
intrusion detection application.

It analyzes network flow records and classifies them
into two categories:

- **BENIGN:** Normal network traffic.
- **DDoS:** Potential Distributed Denial of Service traffic.

### Technologies

| Technology | Purpose |
|---|---|
| Python | Core development |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Random Forest | Traffic classification |
| Streamlit | Interactive dashboard |
| Joblib | Model persistence |

### Dataset

CIC-IDS2017

### Model

Random Forest Classifier

### Current Capabilities

- CSV-based traffic analysis
- Binary intrusion classification
- Prediction confidence and severity
- Actual vs predicted validation
- Confusion matrix
- Feature importance
- Downloadable reports

### Limitations

- Not connected to live network traffic.
- Detects only BENIGN and DDoS classes.
- Predictions depend on compatible input features.
- Not a replacement for production security monitoring.
""")

    st.write("")

    st.markdown("### Developer Project")

    st.write("CyberShield AI | 30 Days AI Project Challenge")

    st.write("GitHub: [21vicky/CyberShield-AI](https://github.com/21vicky/CyberShield-AI)")


# ==========================================================
# FOOTER
# ==========================================================

html("""
<div class="footer">
    CyberShield AI v2.0 | Intelligent Network Intrusion Detection |
    Built with Python and Streamlit
</div>
""")
