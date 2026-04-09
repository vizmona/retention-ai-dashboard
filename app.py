import os
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Vizmona | Retention AI",
    page_icon="📞",
    layout="wide"
)

# ---------- Style ----------
st.markdown("""
<style>
.block-container {
    padding-top: 1rem;
    padding-bottom: 1rem;
    max-width: 1350px;
}
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(128,128,128,0.22);
    padding: 14px;
    border-radius: 16px;
}
div[data-testid="stDataFrame"] {
    border: 1px solid rgba(128,128,128,0.22);
    border-radius: 16px;
    overflow: hidden;
}
.hero-box {
    padding: 22px 24px;
    border: 1px solid rgba(128,128,128,0.22);
    border-radius: 18px;
    background: rgba(255,255,255,0.02);
    margin-bottom: 18px;
}
.small-note {
    color: #9aa0a6;
    font-size: 0.92rem;
}
.section-card {
    padding: 16px 18px;
    border: 1px solid rgba(128,128,128,0.18);
    border-radius: 16px;
    background: rgba(255,255,255,0.015);
    margin-bottom: 14px;
}
.action-box {
    padding: 14px 16px;
    border-radius: 14px;
    border: 1px solid rgba(128,128,128,0.18);
    background: rgba(255,255,255,0.02);
    min-height: 86px;
}
.action-title {
    font-size: 0.82rem;
    color: #9aa0a6;
    margin-bottom: 6px;
}
.action-value {
    font-size: 1.02rem;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")
CALLS_FILE = os.path.join(DATA_DIR, "analyzed_calls_v6.csv")
SUMMARY_FILE = os.path.join(DATA_DIR, "analyzed_calls_v6_summary.csv")


# ---------- Load data ----------
@st.cache_data(show_spinner=False)
def load_calls(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)

    for col in ["outcome", "risk_level", "main_issue", "price_objection_flag", "customer_intent"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower()

    if "conversion_probability" in df.columns:
        df["conversion_probability"] = pd.to_numeric(df["conversion_probability"], errors="coerce")

    return df


@st.cache_data(show_spinner=False)
def load_summary(file_path: str) -> pd.DataFrame:
    if os.path.exists(file_path):
        try:
            return pd.read_csv(file_path)
        except Exception:
            return pd.DataFrame(columns=["metric", "value"])
    return pd.DataFrame(columns=["metric", "value"])


@st.cache_data(show_spinner=False)
def filter_data(
    df: pd.DataFrame,
    outcome_filter: tuple,
    risk_filter: tuple,
    issue_filter: tuple
) -> pd.DataFrame:
    filtered = df

    if "outcome" in filtered.columns and outcome_filter:
        filtered = filtered[filtered["outcome"].isin(outcome_filter)]
    if "risk_level" in filtered.columns and risk_filter:
        filtered = filtered[filtered["risk_level"].isin(risk_filter)]
    if "main_issue" in filtered.columns and issue_filter:
        filtered = filtered[filtered["main_issue"].isin(issue_filter)]

    return filtered


@st.cache_data(show_spinner=False)
def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


@st.cache_data(show_spinner=False)
def build_probability_bands(prob_series: pd.Series) -> pd.Series:
    bins = [-1, 20, 40, 60, 80, 100]
    labels = ["0-20", "21-40", "41-60", "61-80", "81-100"]
    prob_bands = pd.cut(prob_series.dropna(), bins=bins, labels=labels)
    return prob_bands.value_counts().sort_index()


df = load_calls(CALLS_FILE)
summary_df = load_summary(SUMMARY_FILE)

# ---------- Sidebar ----------
with st.sidebar:
    logo_path = os.path.join(BASE_DIR, "logo.png")
    if os.path.exists(logo_path):
        st.image(logo_path, width=180)

    st.markdown("## Vizmona")
    st.caption("Retention AI")
    st.markdown("### Filters")

    outcome_options = sorted(df["outcome"].dropna().unique().tolist()) if "outcome" in df.columns else []
    risk_options = sorted(df["risk_level"].dropna().unique().tolist()) if "risk_level" in df.columns else []
    issue_options = sorted(df["main_issue"].dropna().unique().tolist()) if "main_issue" in df.columns else []

    outcome_filter = st.multiselect("Outcome", outcome_options, default=outcome_options)
    risk_filter = st.multiselect("Risk", risk_options, default=risk_options)
    issue_filter = st.multiselect("Main Issue", issue_options, default=issue_options)

filtered_df = filter_data(
    df,
    tuple(outcome_filter),
    tuple(risk_filter),
    tuple(issue_filter)
)

# ---------- KPI ----------
total_calls = len(filtered_df)

saved_pct = (filtered_df["outcome"] == "saved").mean() if total_calls and "outcome" in filtered_df.columns else 0
lost_pct = (filtered_df["outcome"] == "lost").mean() if total_calls and "outcome" in filtered_df.columns else 0
partial_pct = (filtered_df["outcome"] == "partial").mean() if total_calls and "outcome" in filtered_df.columns else 0
high_risk_pct = (filtered_df["risk_level"] == "high").mean() if total_calls and "risk_level" in filtered_df.columns else 0
avg_prob = filtered_df["conversion_probability"].mean() if total_calls and "conversion_probability" in filtered_df.columns else 0

driver_df = filtered_df
if total_calls and "outcome" in driver_df.columns and "risk_level" in driver_df.columns:
    driver_df = driver_df[
        (driver_df["outcome"] == "lost") |
        (driver_df["risk_level"] == "high")
    ]

top_issue = (
    driver_df["main_issue"].mode().iloc[0]
    if not driver_df.empty and "main_issue" in driver_df.columns and not driver_df["main_issue"].dropna().empty
    else "n/a"
)

# ---------- Business impact ----------
DEFAULT_VALUE_PER_CALL = 500

at_risk_calls = 0
if total_calls and "risk_level" in filtered_df.columns and "outcome" in filtered_df.columns:
    at_risk_calls = len(
        filtered_df[
            (filtered_df["risk_level"] == "high") |
            (filtered_df["outcome"].isin(["lost", "partial"]))
        ]
    )

# ---------- Header ----------
h1, h2 = st.columns([6, 1])
with h1:
    st.title("📞 Insurance Retention AI")
    st.caption("Client-ready demo for insurance call QA, churn risk, and retention insights")
with h2:
    st.success("Demo Ready")

# ---------- Hero ----------
st.markdown(f"""
<div class="hero-box">
    <h3 style="margin-top:0;">Executive Snapshot</h3>
    <p style="font-size:1.02rem;">
        We analyzed <b>{total_calls}</b> insurance calls and identified
        <b>{lost_pct:.1%}</b> lost calls, <b>{high_risk_pct:.1%}</b> high-risk calls,
        and <b>{top_issue.title()}</b> as the main driver of churn pressure.
    </p>
    <p class="small-note">
        Goal: help retention teams identify risky calls faster, prioritize follow-up, and reduce avoidable churn.
    </p>
</div>
""", unsafe_allow_html=True)

# ---------- KPI row ----------
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Calls", f"{total_calls}")
k2.metric("Saved", f"{saved_pct:.1%}")
k3.metric("Lost", f"{lost_pct:.1%}")
k4.metric("High Risk", f"{high_risk_pct:.1%}")
k5.metric("Avg Save Probability", f"{avg_prob:.1f}")

# ---------- Action section ----------
st.markdown("### What should you do next")

a1, a2, a3 = st.columns(3)
with a1:
    st.markdown("""
    <div class="action-box">
        <div class="action-title">Immediate Focus</div>
        <div class="action-value">Prioritize HIGH RISK calls first</div>
    </div>
    """, unsafe_allow_html=True)

with a2:
    st.markdown(f"""
    <div class="action-box">
        <div class="action-title">Top Issue To Fix</div>
        <div class="action-value">{top_issue.title()}</div>
    </div>
    """, unsafe_allow_html=True)

with a3:
    low_prob_calls = len(filtered_df[filtered_df["conversion_probability"] <= 20]) if "conversion_probability" in filtered_df.columns else 0
    st.markdown(f"""
    <div class="action-box">
        <div class="action-title">Recommended Follow-Up</div>
        <div class="action-value">Review {low_prob_calls} lowest-probability calls</div>
    </div>
    """, unsafe_allow_html=True)

# ---------- Tabs ----------
tab1, tab2, tab3, tab4 = st.tabs([
    "Overview",
    "Priority Calls",
    "Business Drivers",
    "Data Export"
])

# ---------- Tab 1 ----------
with tab1:
    st.markdown("### Performance Overview")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("Outcome")
        if "outcome" in filtered_df.columns and not filtered_df.empty:
            outcome_counts = filtered_df["outcome"].value_counts().sort_values(ascending=False)
            st.bar_chart(outcome_counts)

    with c2:
        st.subheader("Risk")
        if "risk_level" in filtered_df.columns and not filtered_df.empty:
            risk_counts = filtered_df["risk_level"].value_counts().sort_values(ascending=False)
            st.bar_chart(risk_counts)

    with c3:
        st.subheader("Main Issue")
        if "main_issue" in filtered_df.columns and not filtered_df.empty:
            issue_counts = filtered_df["main_issue"].value_counts().sort_values(ascending=False).head(5)
            st.bar_chart(issue_counts)

    st.markdown("### Key Takeaways")

    t1, t2, t3 = st.columns(3)
    with t1:
        st.info(f"**{lost_pct:.1%}** of calls end as lost.")
    with t2:
        st.warning(f"**{high_risk_pct:.1%}** of calls are marked high risk.")
    with t3:
        st.success(f"Top churn driver: **{top_issue.title()}**")

    st.markdown("### AI Insight")
    st.info(
        f"Most lost or high-risk customers are associated with **{top_issue.title()}**. "
        f"This indicates the strongest current retention pressure is linked to that issue."
    )

# ---------- Tab 2 ----------
with tab2:
    st.markdown("### Priority Calls")

    priority_calls = filtered_df.copy()

    if "risk_level" in priority_calls.columns and "outcome" in priority_calls.columns:
        priority_calls = priority_calls[
            (priority_calls["risk_level"] == "high") |
            (priority_calls["outcome"].isin(["lost", "partial"]))
        ]

    if "conversion_probability" in priority_calls.columns:
        priority_calls = priority_calls.sort_values("conversion_probability", ascending=True)

    if "risk_level" in priority_calls.columns:
        priority_calls["action"] = priority_calls["risk_level"].map({
            "high": "CALL BACK NOW",
            "medium": "REVIEW",
            "low": "OK"
        }).fillna("REVIEW")

    if "outcome" in priority_calls.columns:
        priority_calls.loc[priority_calls["outcome"] == "lost", "action"] = "SAVE ATTEMPT"
        priority_calls.loc[priority_calls["outcome"] == "partial", "action"] = "FOLLOW UP"

    priority_cols = [
        col for col in [
            "call_id",
            "outcome",
            "risk_level",
            "main_issue",
            "customer_intent",
            "conversion_probability",
            "action",
            "about",
            "scenario_family"
        ] if col in priority_calls.columns
    ]

    show_count = st.slider("Rows to display", min_value=10, max_value=100, value=25, step=5)

    st.dataframe(
        priority_calls[priority_cols].head(show_count),
        use_container_width=True,
        height=520
    )

# ---------- Tab 3 ----------
with tab3:
    st.markdown("### Business Drivers")

    value_per_call = st.slider(
        "Estimated value per customer ($)",
        min_value=100,
        max_value=2000,
        value=DEFAULT_VALUE_PER_CALL,
        step=100
    )

    estimated_impact = at_risk_calls * value_per_call

    d1, d2, d3 = st.columns(3)

    with d1:
        st.metric("Lost Calls", f"{lost_pct:.1%}")
        st.caption("Customers already lost after interaction")

    with d2:
        at_risk_pressure = partial_pct + high_risk_pct
        st.metric("At-Risk Pressure", f"{at_risk_pressure:.1%}")
        st.caption("Partial outcomes plus high-risk signals")

    with d3:
        st.metric("Top Driver", top_issue.title() if isinstance(top_issue, str) else "N/A")
        st.caption("Most common driver among lost / high-risk calls")

    st.markdown("### Conversion Probability Bands")

    if "conversion_probability" in filtered_df.columns and not filtered_df.empty:
        prob_series = filtered_df["conversion_probability"].dropna()
        if not prob_series.empty:
            band_counts = build_probability_bands(prob_series)
            st.bar_chart(band_counts)

    st.markdown("### Estimated Business Impact")

    impact1, impact2 = st.columns([1, 2])

    with impact1:
        st.metric("At-Risk Calls", f"{at_risk_calls}")
        st.metric("Potential Recoverable Value", f"${estimated_impact:,.0f}")

    with impact2:
        st.markdown(f"""
        <div class="section-card">
            <b>Impact logic:</b><br>
            This demo assumes an estimated value of <b>${value_per_call:,}</b> per at-risk call.<br><br>
            Current filtered view shows <b>{at_risk_calls}</b> calls needing attention,
            which represents an estimated <b>${estimated_impact:,.0f}</b> retention opportunity.
        </div>
        """, unsafe_allow_html=True)

        improvement_calls = int(at_risk_calls * 0.15)
        improvement_value = improvement_calls * value_per_call

        st.markdown(f"""
        <div class="section-card">
            <b>Potential improvement scenario:</b><br>
            If the agency improves retention handling on just <b>15%</b> of at-risk calls,
            that could protect approximately <b>{improvement_calls}</b> customers,
            or about <b>${improvement_value:,.0f}</b> in value.
        </div>
        """, unsafe_allow_html=True)

# ---------- Tab 4 ----------
with tab4:
    st.markdown("### Export")
    st.caption("Use filtered data for follow-up analysis or client sharing.")

    csv_data = to_csv_bytes(filtered_df)
    st.download_button(
        "Download filtered CSV",
        data=csv_data,
        file_name="filtered_calls.csv",
        mime="text/csv"
    )

    with st.expander("Show full filtered data"):
        st.dataframe(filtered_df, use_container_width=True, height=380)