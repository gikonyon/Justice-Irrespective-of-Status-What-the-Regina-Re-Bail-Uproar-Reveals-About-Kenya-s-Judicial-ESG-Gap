import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Kenya Judicial Bail Equity ESG Scorecard",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# SAMPLE DATASET (Matches the Audit Template Schema)
# -----------------------------------------------------------------------------
SAMPLE_CSV = """case_id,court_station,court_tier,offense_category,max_penalty_months,legal_rep_yn,bir_requested_yn,bail_type,cash_bail_ksh,bond_surety_ksh,written_reasons_yn,days_to_release,released_yn
CR-2026-001,Milimani High Court,High Court,Accessory after the fact,36,Y,Y,Cash/Bond,200000,400000,Y,1,Y
CR-2026-002,Milimani High Court,High Court,Accessory after the fact,36,Y,Y,Cash/Bond,200000,400000,Y,1,Y
CR-2026-003,Milimani High Court,High Court,Accessory after the fact,36,Y,Y,Cash/Bond,100000,0,Y,2,Y
CR-2026-004,Milimani High Court,High Court,Economic Crime,60,Y,Y,Cash/Bond,500000,1000000,Y,3,Y
CR-2026-005,Milimani High Court,High Court,Assault (Grievous Harm),48,Y,N,Cash/Bond,150000,300000,Y,4,Y
CR-2026-006,Mombasa High Court,High Court,Manslaughter,120,Y,Y,Cash/Bond,300000,600000,Y,5,Y
CR-2026-007,Kisumu High Court,High Court,Robbery (Non-capital),84,N,N,Cash/Bond,250000,500000,N,21,N
CR-2026-008,Nakuru High Court,High Court,Accessory after the fact,36,Y,Y,Free Bond,0,200000,Y,1,Y
CR-2026-009,Makadara Law Courts,Magistrate,Petty Offense (Loitering),3,N,N,Cash Only,5000,0,N,14,N
CR-2026-010,Makadara Law Courts,Magistrate,Hawking / County By-law,3,N,N,Cash Only,10000,0,N,18,N
CR-2026-011,Kibera Law Courts,Magistrate,Traffic / Minor,6,N,Y,Free Bond,0,0,Y,0,Y
CR-2026-012,Kibera Law Courts,Magistrate,Shoplifting (Minor),6,N,N,Cash Only,15000,0,N,22,N
CR-2026-013,Milimani Law Courts,Magistrate,Creating Disturbance,6,N,N,Cash Only,20000,0,N,12,N
CR-2026-014,Milimani Law Courts,Magistrate,Creating Disturbance,6,Y,Y,Free Bond,0,0,Y,1,Y
CR-2026-015,Kiambu Law Courts,Magistrate,Traffic / Minor,6,N,N,Cash Only,5000,0,N,9,N
CR-2026-016,Thika Law Courts,Magistrate,Petty Offense (Trespass),6,N,Y,Free Bond,0,0,Y,2,Y
CR-2026-017,Kakamega Law Courts,Magistrate,Hawking / County By-law,3,N,N,Cash Only,7000,0,N,16,N
CR-2026-018,Machakos Law Courts,Magistrate,Assault (Minor),6,Y,Y,Cash/Bond,20000,50000,Y,2,Y
CR-2026-019,Eldoret Law Courts,Magistrate,Shoplifting (Minor),6,N,N,Cash Only,10000,0,N,11,N
CR-2026-020,Kisii Law Courts,Magistrate,Traffic / Minor,6,N,N,Cash Only,8000,0,N,8,N
"""


# -----------------------------------------------------------------------------
# SCORING ENGINE
# -----------------------------------------------------------------------------
def compute_esg_metrics(df: pd.DataFrame, min_wage_ksh: float) -> dict:
    total = len(df)
    if total == 0:
        return {}

    # Minor/petty offenses subset (<= 6 months max penalty)
    minor_df = df[df["max_penalty_months"] <= 6]

    # S1: Affordability Ratio (Median Cash Bail for minor offenses / Min Wage)
    minor_cash = minor_df[minor_df["cash_bail_ksh"] > 0]["cash_bail_ksh"]
    median_minor_cash = float(minor_cash.median()) if len(minor_cash) > 0 else 0.0
    s1_ratio = median_minor_cash / min_wage_ksh if min_wage_ksh > 0 else 0.0
    s1_score = 20.0 * max(0.0, min(1.0, (2.0 - s1_ratio) / 1.0)) if s1_ratio > 1.0 else 20.0

    # S2: Non-Monetary Bond Share (% minor cases granted Free Bond)
    s2_pct = (minor_df["bail_type"].eq("Free Bond").mean() * 100) if len(minor_df) > 0 else 0.0
    s2_score = 15.0 * min(1.0, s2_pct / 40.0)

    # S3: Representation Parity Gap (Release Rate Rep - Unrep)
    rep_df = df[df["legal_rep_yn"] == "Y"]
    unrep_df = df[df["legal_rep_yn"] == "N"]
    rep_rate = rep_df["released_yn"].eq("Y").mean() * 100 if len(rep_df) > 0 else 0.0
    unrep_rate = unrep_df["released_yn"].eq("Y").mean() * 100 if len(unrep_df) > 0 else 0.0
    s3_gap = rep_rate - unrep_rate
    s3_score = 15.0 * max(0.0, min(1.0, (50.0 - abs(s3_gap)) / 40.0)) if abs(s3_gap) > 10.0 else 15.0

    # S4: Indigent Remand Prevention (% remaining > 7 days in custody)
    s4_pct = (df["days_to_release"] > 7).mean() * 100
    s4_score = 10.0 * max(0.0, min(1.0, (40.0 - s4_pct) / 30.0)) if s4_pct > 10.0 else 10.0

    # G1: Bail Information Report (BIR) Usage
    g1_pct = df["bir_requested_yn"].eq("Y").mean() * 100
    g1_score = 15.0 * min(1.0, g1_pct / 75.0)

    # G2: Inter-Court Disparity (Mean CV of cash bail across offense categories)
    cv_values = []
    for _, grp in df[df["cash_bail_ksh"] > 0].groupby("offense_category"):
        if len(grp) >= 2 and grp["cash_bail_ksh"].mean() > 0:
            cv_values.append(grp["cash_bail_ksh"].std(ddof=0) / grp["cash_bail_ksh"].mean())
    g2_cv = float(np.mean(cv_values)) if cv_values else 0.0
    g2_score = 10.0 * max(0.0, min(1.0, (1.0 - g2_cv) / 0.65)) if g2_cv > 0.35 else 10.0

    # G3: Reasoned Written Rulings
    g3_pct = df["written_reasons_yn"].eq("Y").mean() * 100
    g3_score = 10.0 * (g3_pct / 100.0)

    # G4: Digital Data Transparency (Manual toggle from sidebar)
    social_total = s1_score + s2_score + s3_score + s4_score
    gov_base_total = g1_score + g2_score + g3_score

    return {
        "total_cases": total,
        "s1_ratio": s1_ratio,
        "s1_score": s1_score,
        "median_minor_cash": median_minor_cash,
        "s2_pct": s2_pct,
        "s2_score": s2_score,
        "rep_rate": rep_rate,
        "unrep_rate": unrep_rate,
        "s3_gap": s3_gap,
        "s3_score": s3_score,
        "s4_pct": s4_pct,
        "s4_score": s4_score,
        "g1_pct": g1_pct,
        "g1_score": g1_score,
        "g2_cv": g2_cv,
        "g2_score": g2_score,
        "g3_pct": g3_pct,
        "g3_score": g3_score,
        "social_total": social_total,
        "gov_base_total": gov_base_total,
    }


def grade_from_score(score: float) -> tuple[str, str]:
    if score >= 80:
        return "Grade A — Compliant", "#16a34a"
    if score >= 60:
        return "Grade B — Developing", "#ca8a04"
    if score >= 40:
        return "Grade C — Deficient", "#ea580c"
    return "Grade D — Critical Non-Compliance", "#dc2626"


# -----------------------------------------------------------------------------
# SIDEBAR CONTROLS
# -----------------------------------------------------------------------------
st.sidebar.header("Audit Controls")

uploaded_file = st.sidebar.file_uploader(
    "Upload Bail Audit CSV",
    type=["csv"],
    help="Upload a CSV following the sample schema to override the built-in illustrative dataset.",
)

min_wage_ksh = st.sidebar.number_input(
    "Local Monthly Minimum Wage (KSh)",
    min_value=5000,
    max_value=50000,
    value=15201,
    step=500,
    help="Used as the affordability benchmark for Social Indicator S1.",
)

g4_transparency_score = st.sidebar.slider(
    "G4: Public Digital Data Transparency (0–5 pts)",
    min_value=0.0,
    max_value=5.0,
    value=1.5,
    step=0.5,
    help="Score based on whether disaggregated bail-affordability data is publicly published in SOJAR/CTS.",
)

# Load dataset
if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file)
    data_source_label = f"Uploaded File: {uploaded_file.name}"
else:
    df_raw = pd.read_csv(io.StringIO(SAMPLE_CSV))
    data_source_label = "Built-in Illustrative Sample (20 Cases)"

# Court Tier Filter
available_tiers = sorted(df_raw["court_tier"].dropna().unique().tolist())
selected_tiers = st.sidebar.multiselect(
    "Filter by Court Tier",
    options=available_tiers,
    default=available_tiers,
)

df = df_raw[df_raw["court_tier"].isin(selected_tiers)].copy()

# Download sample template button
st.sidebar.divider()
st.sidebar.download_button(
    label="Download Sample CSV Template",
    data=SAMPLE_CSV,
    file_name="bail_audit_sample.csv",
    mime="text/csv",
)

# -----------------------------------------------------------------------------
# HEADER & TOP METRICS
# -----------------------------------------------------------------------------
st.title("⚖️ Kenya Judicial Bail Equity ESG Scorecard")
st.caption(
    f"Evaluating Social (S) equality and Governance (G) integrity against "
    f"Articles 27, 49(1)(h), and 159(2)(a) of the Constitution of Kenya | *{data_source_label}*"
)

if df.empty:
    st.warning("No cases match the selected filters. Adjust the Court Tier filter in the sidebar.")
    st.stop()

m = compute_esg_metrics(df, min_wage_ksh)
gov_total = m["gov_base_total"] + g4_transparency_score
overall_score = m["social_total"] + gov_total
grade_label, grade_color = grade_from_score(overall_score)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Overall ESG Score", f"{overall_score:.1f} / 100", help="60 pts Social + 40 pts Governance")
col2.metric("Social (S) Pillar", f"{m['social_total']:.1f} / 60")
col3.metric("Governance (G) Pillar", f"{gov_total:.1f} / 40")
col4.markdown(
    f"""
    <div style="padding:10px 14px; border-radius:8px; background:{grade_color}22; border:1px solid {grade_color};">
        <div style="font-size:12px; color:#555;">Assurance Rating</div>
        <div style="font-size:17px; font-weight:700; color:{grade_color};">{grade_label}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()

# -----------------------------------------------------------------------------
# ROW 1: GAUGE + SCORECARD BREAKDOWN
# -----------------------------------------------------------------------------
left_col, right_col = st.columns([1, 1.4])

with left_col:
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=overall_score,
            number={"suffix": " / 100"},
            title={"text": "Judicial Bail Equity ESG Index"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": grade_color},
                "steps": [
                    {"range": [0, 40], "color": "#fee2e2"},
                    {"range": [40, 60], "color": "#ffedd5"},
                    {"range": [60, 80], "color": "#fef9c3"},
                    {"range": [80, 100], "color": "#dcfce7"},
                ],
                "threshold": {"line": {"color": "black", "width": 3}, "value": 80},
            },
        )
    )
    fig_gauge.update_layout(height=320, margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig_gauge, use_container_width=True)

with right_col:
    scorecard_df = pd.DataFrame(
        [
            {"Indicator": "S1: Affordability Ratio (Minor Offenses)", "Pillar": "Social", "Weight": 20, "Score": m["s1_score"], "Observed": f"{m['s1_ratio']:.2f}x min wage"},
            {"Indicator": "S2: Non-Monetary / Free Bond Share", "Pillar": "Social", "Weight": 15, "Score": m["s2_score"], "Observed": f"{m['s2_pct']:.1f}%"},
            {"Indicator": "S3: Representation Parity Gap", "Pillar": "Social", "Weight": 15, "Score": m["s3_score"], "Observed": f"{m['s3_gap']:+.1f} pp"},
            {"Indicator": "S4: Remand >7 Days Rate", "Pillar": "Social", "Weight": 10, "Score": m["s4_score"], "Observed": f"{m['s4_pct']:.1f}%"},
            {"Indicator": "G1: Bail Info Report (BIR) Usage", "Pillar": "Governance", "Weight": 15, "Score": m["g1_score"], "Observed": f"{m['g1_pct']:.1f}%"},
            {"Indicator": "G2: Inter-Court Disparity (CV)", "Pillar": "Governance", "Weight": 10, "Score": m["g2_score"], "Observed": f"CV = {m['g2_cv']:.2f}"},
            {"Indicator": "G3: Written 'Compelling Reasons'", "Pillar": "Governance", "Weight": 10, "Score": m["g3_score"], "Observed": f"{m['g3_pct']:.1f}%"},
            {"Indicator": "G4: Digital Data Transparency", "Pillar": "Governance", "Weight": 5, "Score": g4_transparency_score, "Observed": f"{g4_transparency_score:.1f} / 5.0"},
        ]
    )
    scorecard_df["Achievement %"] = (scorecard_df["Score"] / scorecard_df["Weight"]) * 100

    fig_bar = px.bar(
        scorecard_df.sort_values("Achievement %"),
        x="Achievement %",
        y="Indicator",
        color="Pillar",
        orientation="h",
        text=scorecard_df.sort_values("Achievement %")["Achievement %"].map(lambda v: f"{v:.0f}%"),
        color_discrete_map={"Social": "#2563eb", "Governance": "#0f766e"},
        title="Indicator Achievement vs. Constitutional Benchmark (%)",
    )
    fig_bar.update_layout(height=320, xaxis_range=[0, 105], margin=dict(l=10, r=20, t=40, b=20))
    st.plotly_chart(fig_bar, use_container_width=True)

# -----------------------------------------------------------------------------
# ROW 2: EQUITY ANALYTICS (REPRESENTATION & COURT TIER)
# -----------------------------------------------------------------------------
st.subheader("Social & Governance Diagnostic Breakdown")
c1, c2 = st.columns(2)

with c1:
    rep_summary = (
        df.groupby("legal_rep_yn")["released_yn"]
        .apply(lambda s: s.eq("Y").mean() * 100)
        .reset_index(name="Release Rate (%)")
    )
    rep_summary["Legal Representation"] = rep_summary["legal_rep_yn"].map(
        {"Y": "Represented (Advocate)", "N": "Unrepresented"}
    )
    fig_rep = px.bar(
        rep_summary,
        x="Legal Representation",
        y="Release Rate (%)",
        color="Legal Representation",
        text_auto=".1f",
        title="Release Rate by Legal Representation Status",
        color_discrete_map={"Represented (Advocate)": "#16a34a", "Unrepresented": "#dc2626"},
    )
    fig_rep.update_layout(yaxis_range=[0, 105], showlegend=False, height=340)
    st.plotly_chart(fig_rep, use_container_width=True)

with c2:
    fig_days = px.box(
        df,
        x="court_tier",
        y="days_to_release",
        color="bail_type",
        points="all",
        hover_data=["case_id", "offense_category", "cash_bail_ksh"],
        title="Days in Custody Before Release by Court Tier & Bail Type",
        labels={
            "court_tier": "Court Tier",
            "days_to_release": "Days to Release / Remanded",
            "bail_type": "Bail Type",
        },
    )
    fig_days.update_layout(height=340)
    st.plotly_chart(fig_days, use_container_width=True)

# -----------------------------------------------------------------------------
# SCORECARD TABLE & RAW CASE DATA
# -----------------------------------------------------------------------------
with st.expander("View Full Weighted Scorecard Table", expanded=True):
    st.dataframe(
        scorecard_df.style.format({"Score": "{:.1f}", "Achievement %": "{:.1f}%"}),
        use_container_width=True,
        hide_index=True,
    )

with st.expander("Inspect Raw Case Dataset"):
    st.dataframe(df, use_container_width=True, hide_index=True)
