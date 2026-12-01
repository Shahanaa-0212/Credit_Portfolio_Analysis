
from pathlib import Path
import json

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Credit Portfolio Analysis",
    page_icon="📊",
    layout="wide"
)

DATA_PATH = Path(__file__).parent / "dashboard_data.json"

CLUSTER_COLORS = {
    "0": "#2563EB",
    "1": "#F59E0B",
    "2": "#10B981"
}

@st.cache_data
def load_data():
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

st.title("Credit Portfolio Analysis")
st.caption("Unsupervised borrower segmentation using K-Means clustering")

if not DATA_PATH.exists():
    st.error("Dashboard data file is missing. Please add dashboard_data.json.")
    st.stop()

try:
    dashboard_data = load_data()
except Exception as error:
    st.error(f"Unable to load dashboard data: {error}")
    st.stop()

cluster_summary = pd.DataFrame(dashboard_data["cluster_summary"])
category_profiles = dashboard_data["category_profiles"]
default_counts = pd.DataFrame(dashboard_data["default_counts"])

page = st.sidebar.selectbox(
    "Navigate",
    [
        "Portfolio Overview",
        "Cluster Comparison",
        "Borrower Profiles",
        "Default Analysis",
        "Business Insights"
    ]
)

st.sidebar.markdown("---")
st.sidebar.metric("Sampled Borrowers", f"{dashboard_data['total_borrowers']:,}")
st.sidebar.metric("Identified Clusters", len(cluster_summary))

if page == "Portfolio Overview":

    st.header("Portfolio Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Borrowers Analyzed", f"{dashboard_data['total_borrowers']:,}")
    col2.metric("Average Revenue", f"${dashboard_data['overall_revenue']:,.0f}")
    col3.metric("Average Loan", f"${dashboard_data['overall_loan']:,.0f}")
    col4.metric("Historical Default Rate", f"{dashboard_data['overall_default_rate']:.2f}%")

    left, right = st.columns(2)

    with left:
        fig = px.pie(
            cluster_summary,
            names="Cluster",
            values="Borrowers",
            hole=0.45,
            title="Borrower Distribution Across Clusters",
            color="Cluster",
            color_discrete_map=CLUSTER_COLORS
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.bar(
            cluster_summary,
            x="Cluster",
            y="Portfolio_Share",
            color="Cluster",
            text_auto=".2f",
            title="Portfolio Share by Cluster",
            labels={"Portfolio_Share": "Portfolio Share (%)"},
            color_discrete_map=CLUSTER_COLORS
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cluster Summary")
    st.dataframe(cluster_summary.round(2), use_container_width=True)


elif page == "Cluster Comparison":

    st.header("Cluster Comparison")

    metric = st.selectbox(
        "Choose a metric",
        [
            "Average_Revenue",
            "Average_Loan",
            "Average_DTI",
            "Average_FICO",
            "Default_Rate"
        ]
    )

    fig = px.bar(
        cluster_summary,
        x="Cluster",
        y=metric,
        color="Cluster",
        text_auto=".2f",
        title=f"{metric.replace('_', ' ')} Across Clusters",
        color_discrete_map=CLUSTER_COLORS
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Numerical Characteristics")

    selected_metrics = [
        "Average_Revenue",
        "Average_Loan",
        "Average_DTI",
        "Average_FICO"
    ]

    comparison = cluster_summary.melt(
        id_vars="Cluster",
        value_vars=selected_metrics,
        var_name="Metric",
        value_name="Value"
    )

    fig = px.bar(
        comparison,
        x="Cluster",
        y="Value",
        color="Cluster",
        facet_col="Metric",
        facet_col_wrap=2,
        title="Numerical Profile Comparison",
        labels={"Value": "Average Value"},
        color_discrete_map=CLUSTER_COLORS
    )

    fig.update_layout(showlegend=False)
    fig.update_yaxes(matches=None)
    fig.for_each_annotation(
        lambda annotation: annotation.update(
            text=annotation.text.split("=")[-1].replace("_", " ")
        )
    )

    st.plotly_chart(fig, use_container_width=True)


elif page == "Borrower Profiles":

    st.header("Borrower Profiles")

    category = st.selectbox(
        "Select borrower characteristic",
        [
            "emp_length",
            "purpose",
            "home_ownership_n",
            "addr_state"
        ]
    )

    profile = pd.DataFrame(category_profiles[category])

    top_categories = (
        profile.groupby(category)["Borrowers"]
        .sum()
        .nlargest(10)
        .index
    )

    filtered = profile[profile[category].isin(top_categories)]

    fig = px.bar(
        filtered,
        x=category,
        y="Percentage",
        color="Cluster",
        barmode="group",
        title=f"{category.replace('_', ' ').title()} Distribution by Cluster",
        labels={"Percentage": "Borrowers (%)"},
        color_discrete_map=CLUSTER_COLORS
    )

    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(filtered.round(2), use_container_width=True)


elif page == "Default Analysis":

    st.header("Historical Default Analysis")

    st.metric(
        "Overall Historical Default Rate",
        f"{dashboard_data['overall_default_rate']:.2f}%"
    )

    fig = px.bar(
        cluster_summary,
        x="Cluster",
        y="Default_Rate",
        color="Cluster",
        text_auto=".2f",
        title="Historical Default Rate by Cluster",
        labels={"Default_Rate": "Default Rate (%)"},
        color_discrete_map=CLUSTER_COLORS
    )

    st.plotly_chart(fig, use_container_width=True)

    default_counts["Status"] = default_counts["Default"].map({
        0: "Non-Default",
        1: "Default"
    })

    fig = px.bar(
        default_counts,
        x="Cluster",
        y="Borrowers",
        color="Status",
        barmode="group",
        title="Default and Non-Default Borrowers",
        color_discrete_map={
            "Non-Default": "#60A5FA",
            "Default": "#F87171"
        }
    )

    st.plotly_chart(fig, use_container_width=True)


elif page == "Business Insights":

    st.header("Business Insights")

    highest_revenue = cluster_summary.loc[
        cluster_summary["Average_Revenue"].idxmax()
    ]

    highest_default = cluster_summary.loc[
        cluster_summary["Default_Rate"].idxmax()
    ]

    largest_cluster = cluster_summary.loc[
        cluster_summary["Borrowers"].idxmax()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Highest Average Revenue",
        f"Cluster {highest_revenue['Cluster']}"
    )

    col2.metric(
        "Highest Historical Default",
        f"Cluster {highest_default['Cluster']}"
    )

    col3.metric(
        "Largest Borrower Segment",
        f"Cluster {largest_cluster['Cluster']}"
    )

    st.subheader("Segment Recommendations")

    recommendations = {
        "0": (
            "Established Mortgage-Holding Borrowers",
            "Explore suitable higher-value loan products while maintaining affordability checks."
        ),
        "1": (
            "Mixed-Housing Borrowers",
            "Consider flexible loan products and monitor repayment patterns."
        ),
        "2": (
            "Rent-Oriented Borrowers",
            "Consider additional affordability assessment and repayment support."
        )
    }

    for _, row in cluster_summary.iterrows():

        cluster_id = str(row["Cluster"])

        name, recommendation = recommendations.get(
            cluster_id,
            ("Borrower Segment", "Review the segment profile before selecting a strategy.")
        )

        with st.expander(f"Cluster {cluster_id}: {name}"):

            st.write(recommendation)
            st.write(f"Borrowers: {int(row['Borrowers']):,}")
            st.write(f"Average revenue: ${row['Average_Revenue']:,.2f}")
            st.write(f"Average FICO: {row['Average_FICO']:.2f}")
            st.write(f"Historical default rate: {row['Default_Rate']:.2f}%")

    st.info(
        "These are exploratory segment-level insights, not individual credit "
        "decisions. Historical default patterns do not establish causation."
    )

st.sidebar.markdown("---")
st.sidebar.caption("Credit Portfolio Analysis | K-Means Segmentation")
    