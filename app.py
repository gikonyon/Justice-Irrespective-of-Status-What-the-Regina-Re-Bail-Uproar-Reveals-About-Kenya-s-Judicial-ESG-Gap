import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Kenya Bail Equity Scorecard", page_icon="⚖️", layout="wide")

MIN_N = 10        # fewer eligible cases: indicator is not scored
MIN_COVER = 70    # fewer weighted points measured: no grade

YN = ["fine_only_yn", "non_violent_yn", "rep_yn", "bail_contested_yn",
      "bir_on_file_yn", "released_yn", "other_hold_yn"]
COLUMNS = ["case_code", "offence_code", "offence_group", "max_penalty_months",
           "fine_only_yn", "non_violent_yn", "bail_type", "cash_bail_ksh",
           "min_monthly_wage_ksh", "income_recorded_ksh", "rep_yn", "bail_contested_yn",
           "bir_on_file_yn", "written_reasons_yn", "released_yn",
           "days_held_after_order", "other_hold_yn"]


def synthetic_demo(n=200):
    """Random data to show how the app works. Describes no court or person."""
    r = np.random.default_rng(1)
    bt = r.choice(["cash", "surety", "free", "denied"], n, p=[.6, .1, .2, .1])
    yn = lambda p: r.choice(["Y", "N"], n, p=[p, 1 - p])
    return pd.DataFrame(dict(
        case_code=[f"DEMO-{i:03d}" for i in range(n)], offence_code=r.choice(["X", "Y"], n),
        offence_group=r.choice(["Group A", "Group B"], n),
        max_penalty_months=r.choice([3, 24, 36, 84], n), fine_only_yn=yn(.05),
        non_violent_yn=yn(.7), bail_type=bt,
        cash_bail_ksh=np.where(bt == "cash", r.integers(1000, 50000, n), np.nan),
        min_monthly_wage_ksh=15000, income_recorded_ksh=np.nan, rep_yn=yn(.4),
        bail_contested_yn=yn(.2), bir_on_file_yn=yn(.4), written_reasons_yn=yn(.9),
        released_yn=yn(.8), days_held_after_order=r.integers(0, 30, n), other_hold_yn=yn(.05)))


def clean(df):
    """Return the cleaned data and a list of problems that would distort scores."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        return df, ["Missing columns: " + ", ".join(missing)]
    df, problems = df.copy(), []
    for c in YN + ["written_reasons_yn"]:
        df[c] = df[c].astype(str).str.strip().str.upper()
    df["bail_type"] = df["bail_type"].astype(str).str.strip().str.lower()
    for c in ["max_penalty_months", "cash_bail_ksh", "min_monthly_wage_ksh",
              "days_held_after_order"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in YN:
        if (~df[c].isin(["Y", "N"])).any():
            problems.append(f"{c}: every row needs Y or N")
    if (~df["bail_type"].isin(["cash", "surety", "free", "denied"])).any():
        problems.append("bail_type: use cash, surety, free or denied")
    for c in ["max_penalty_months", "days_held_after_order"]:
        if df[c].isna().any():
            problems.append(f"{c}: every row needs a number")
    cash = df[df["bail_type"] == "cash"]
    if cash["cash_bail_ksh"].isna().any() or not cash["min_monthly_wage_ksh"].gt(0).all():
        problems.append("Cash rows need cash_bail_ksh and min_monthly_wage_ksh")
    if (~df.loc[df["bail_type"] == "denied", "written_reasons_yn"].isin(["Y", "N"])).any():
        problems.append("written_reasons_yn: every denied row needs Y or N")
    return df, problems


def points_low(x, cuts):    # lower is better; cuts earn 5, 4, 3, 2, 1
    return next((5 - i for i, c in enumerate(cuts) if x <= c), 0)


def points_high(x, cuts):   # higher is better
    return next((5 - i for i, c in enumerate(cuts) if x >= c), 0)


def compute(df, g4):
    money = df["bail_type"].isin(["cash", "surety"])
    minor = df["fine_only_yn"].eq("Y") | df["max_penalty_months"].le(6)
    held7 = df["days_held_after_order"].gt(7)
    known = df["released_yn"].eq("Y") | held7   # else 7-day outcome not yet known
    rows = []

    def add(name, pillar, weight, n, value, scorer, fmt):
        ok = n >= MIN_N
        rows.append(dict(Indicator=name, Pillar=pillar, Weight=weight, Cases=n,
                         Observed=fmt.format(value) if ok else "Too few cases",
                         Score=scorer(value) if ok else np.nan))

    s1 = df[df["bail_type"].eq("cash") & df["non_violent_yn"].eq("Y")]
    ratio = s1["cash_bail_ksh"] / s1["min_monthly_wage_ksh"]
    add("S1 Affordability", "Social", 15, len(ratio), ratio.median(),
        lambda v: points_low(v, [0.5, 1, 2, 3, 5]), "{:.2f}x min wage")

    s2 = df[df["non_violent_yn"].eq("Y") & ~minor & df["max_penalty_months"].le(36)
            & df["bail_type"].ne("denied")]
    add("S2 Non-monetary release", "Social", 15, len(s2), 100 * s2["bail_type"].eq("free").mean(),
        lambda v: points_high(v, [50, 40, 30, 20, 10]), "{:.1f}%")

    s3 = df[money & known & df["other_hold_yn"].eq("N")]
    add("S3 Money-linked detention", "Social", 20, len(s3), 100 * held7[s3.index].mean(),
        lambda v: points_low(v, [5, 10, 20, 30, 40]), "{:.1f}% held over 7 days")

    gaps, sizes = [], []
    for _, g in s3.groupby("offence_group"):
        a, b = g[g["rep_yn"] == "Y"], g[g["rep_yn"] == "N"]
        if len(a) >= MIN_N and len(b) >= MIN_N:
            gaps.append(100 * ((~held7[a.index]).mean() - (~held7[b.index]).mean()))
            sizes.append(len(g))
    add("S4 Representation gap", "Social", 10, sum(sizes),
        np.average(gaps, weights=sizes) if sizes else 0,
        lambda v: points_low(v, [5, 10, 15, 20, 30]), "{:+.1f} points")

    g1 = df[df["bail_contested_yn"].eq("Y") | (money & held7)]
    add("G1 Bail information", "Governance", 15, len(g1), 100 * g1["bir_on_file_yn"].eq("Y").mean(),
        lambda v: points_high(v, [75, 60, 45, 30, 15]), "{:.1f}% with report")

    cvs, sizes = [], []
    for _, g in df[df["bail_type"] == "cash"].groupby("offence_code")["cash_bail_ksh"]:
        if len(g) >= MIN_N and g.mean() > 0:
            cvs.append(g.std() / g.mean())
            sizes.append(len(g))
    add("G2 Consistency", "Governance", 10, sum(sizes),
        np.average(cvs, weights=sizes) if sizes else 0,
        lambda v: points_low(v, [0.35, 0.5, 0.65, 0.8, 1]), "CV {:.2f}")

    g3 = df[df["bail_type"] == "denied"]
    add("G3 Written reasons", "Governance", 10, len(g3), 100 * g3["written_reasons_yn"].eq("Y").mean(),
        lambda v: points_high(v, [100, 95, 90, 80, 70]), "{:.1f}%")

    rows.append(dict(Indicator="G4 Public data", Pillar="Governance", Weight=5, Cases=None,
                     Observed=f"{g4} of 5 items", Score=g4))

    card = pd.DataFrame(rows)
    card["Points"] = card["Weight"] * card["Score"] / 5
    breaches = df[minor & df["other_hold_yn"].eq("N") & df["days_held_after_order"].gt(0)]
    return card, breaches, s3.assign(within7=~held7[s3.index])


def grade(score, confirmed):
    letter = "A" if score >= 80 else "B" if score >= 60 else "C" if score >= 40 else "D"
    return "C" if confirmed and letter in "AB" else letter


st.sidebar.header("Audit Controls")
up = st.sidebar.file_uploader("Upload one station's CSV", type="csv")
demo = st.sidebar.checkbox("Show synthetic demo data", value=False, disabled=up is not None)
st.sidebar.subheader("G4: what is published?")
items = ["Bail type", "Amount", "Time to release", "Breakdown by station", "Breakdown by offence"]
g4 = sum(st.sidebar.checkbox(i) for i in items)
st.sidebar.divider()
st.sidebar.download_button("Download CSV template", ",".join(COLUMNS) + "\n",
                           "bail_pilot.csv", "text/csv")

st.title("⚖️ Kenya Judicial Bail Equity Scorecard")
st.caption("Pilot research instrument. Weights and bands are proposals, not legal standards. "
           "Constitution of Kenya, Articles 27, 48, 49, 50(2)(g)-(h) and 159(2)(a).")

if up is not None:
    raw = pd.read_csv(up)
elif demo:
    raw = synthetic_demo()
    st.warning("SYNTHETIC DATA: random values. These results say nothing about any court.")
else:
    st.info("Upload a CSV, or tick 'Show synthetic demo data' in the sidebar.")
    st.stop()

df, problems = clean(raw)
if problems:
    st.error("Fix the file before scoring:\n\n" + "\n".join(f"- {p}" for p in problems))
    st.stop()
if df.empty:
    st.warning("The file has no case rows.")
    st.stop()

card, breaches, s3 = compute(df, g4)

confirmed = 0
if len(breaches):
    st.error(f"Article 49(2): {len(breaches)} possible breach(es). Check each on file.")
    confirmed = st.number_input("Breaches confirmed on file", 0, len(breaches), 0)

scored = card.dropna(subset=["Score"])
cover = int(scored["Weight"].sum())
graded = cover >= MIN_COVER
overall = 100 * scored["Points"].sum() / cover

c1, c2, c3 = st.columns(3)
c1.metric("Score (rescaled)", f"{overall:.1f} / 100" if graded else "Not graded")
c2.metric("Weight measured", f"{cover} / 100")
label = grade(overall, confirmed) if graded else "None"
if graded and len(breaches) and not confirmed:
    label += " (provisional)"
c3.metric("Grade", label)
st.divider()

left, right = st.columns([1, 1.4])
with left:
    if graded:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=round(overall, 1),
            gauge={"axis": {"range": [0, 100]}, "steps": [
                {"range": [0, 40], "color": "#fee2e2"}, {"range": [40, 60], "color": "#ffedd5"},
                {"range": [60, 80], "color": "#fef9c3"}, {"range": [80, 100], "color": "#dcfce7"}]}))
        fig.update_layout(height=320, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, width="stretch")
    else:
        st.info(f"Only {cover} points could be measured; {MIN_COVER} are needed for a grade.")
with right:
    bars = scored.assign(Achievement=scored["Score"] * 20)
    fig = px.bar(bars, x="Achievement", y="Indicator", color="Pillar", orientation="h",
                 title="Achievement by scored indicator (%)")
    fig.update_layout(height=320, xaxis_range=[0, 105], yaxis_autorange="reversed")
    st.plotly_chart(fig, width="stretch")

st.subheader("Diagnostics")
a, b = st.columns(2)
with a:
    if len(s3):
        rep = s3.groupby(["offence_group", "rep_yn"])["within7"].agg(["mean", "size"]).reset_index()
        rep["Released within 7 days (%)"] = 100 * rep["mean"]
        fig = px.bar(rep, x="offence_group", y="Released within 7 days (%)", color="rep_yn",
                     barmode="group", hover_data=["size"], title="Money bail: release by representation",
                     labels={"rep_yn": "Represented", "offence_group": "Offence group"})
        st.plotly_chart(fig, width="stretch")
with b:
    fig = px.box(df, x="offence_group", y="days_held_after_order", color="bail_type",
                 title="Days held after the bail order")
    st.plotly_chart(fig, width="stretch")

st.subheader("Scorecard")
st.dataframe(card, width="stretch", hide_index=True)
with st.expander("Possible Article 49(2) breaches"):
    st.dataframe(breaches, width="stretch", hide_index=True)
with st.expander("Raw case data"):
    st.dataframe(df, width="stretch", hide_index=True)
