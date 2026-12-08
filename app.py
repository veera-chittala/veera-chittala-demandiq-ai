from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.database import (
    clear_prediction_history,
    fetch_recent_predictions,
    init_db,
    log_prediction,
)
from src.features import BASE_FEATURES, engineer_features
from src.gtm_analytics import build_gtm_account_dataset
from src.ml_pipeline import (
    DATA_PATH,
    assign_priority,
    explain_single_lead,
    load_or_train_bundle,
    predict_dataframe,
    suggested_sales_action,
    train_and_benchmark,
)
from src.modules_ui import (
    render_ab_testing,
    render_account_intelligence,
    render_account_scoring,
    render_buyer_intent,
    render_campaign_optimization,
    render_customer_segmentation,
    render_explainable_ai_shap,
    render_firmographic_intelligence,
    render_model_monitoring,
    render_recommendation_engine,
    render_technographic_intelligence,
)
from src.ui_theme import (
    apply_enterprise_theme,
    apply_plotly_dark_layout,
    render_kpi_card,
)

st.set_page_config(
    page_title="DEMANDIQ AI | B2B Lead Scoring & GTM Intelligence",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_enterprise_theme()
init_db()


@st.cache_resource
def get_model_bundle():
    """Load or train the DemandIQ AI model bundle."""
    return load_or_train_bundle()


@st.cache_data
def get_default_dataset() -> pd.DataFrame:
    """Load the baseline dataset from data/leads.csv."""
    if not DATA_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(DATA_PATH)


def prepare_scored_leads(
    df: pd.DataFrame,
    pipeline,
    high_threshold: float,
    medium_threshold: float,
) -> pd.DataFrame:
    """Attach Lead ID, engineered tiers, predicted probabilities, priorities, and GTM attributes."""
    scored = engineer_features(df)
    if "lead_id" not in scored.columns:
        scored.insert(0, "lead_id", [f"LEAD-{i + 1:04d}" for i in range(len(scored))])

    probs = predict_dataframe(pipeline, df)
    scored["predicted_probability"] = probs
    scored["priority_category"] = [
        assign_priority(p, high_threshold, medium_threshold) for p in probs
    ]
    return build_gtm_account_dataset(scored)


def render_executive_overview(
    scored_df: pd.DataFrame,
    active_model_name: str,
    active_metrics: dict,
    high_threshold: float,
    medium_threshold: float,
    avg_deal_value: float,
) -> None:
    """Executive Overview dashboard."""
    st.subheader("Executive Overview")

    total_leads = len(scored_df)
    has_target = "converted" in scored_df.columns
    converted_customers = int(scored_df["converted"].sum()) if has_target else 0
    overall_conv_rate = float(scored_df["converted"].mean()) if has_target else 0.0
    high_potential_count = int(
        (scored_df["priority_category"] == "High potential").sum()
    )
    avg_pred_prob = float(scored_df["predicted_probability"].mean())
    expected_pipeline = float(scored_df["predicted_probability"].sum()) * avg_deal_value

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.markdown(
        render_kpi_card("Total Leads Analysed", f"{total_leads:,}", "Active dataset"),
        unsafe_allow_html=True,
    )
    k2.markdown(
        render_kpi_card(
            "Converted Customers",
            f"{converted_customers:,}" if has_target else "N/A",
            "Historical outcomes",
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        render_kpi_card(
            "Overall Conversion Rate",
            f"{overall_conv_rate:.1%}" if has_target else "N/A",
            "Baseline win rate",
        ),
        unsafe_allow_html=True,
    )
    k4.markdown(
        render_kpi_card(
            "High-Potential Leads",
            f"{high_potential_count:,}",
            f"Score ≥ {high_threshold:.0%}",
        ),
        unsafe_allow_html=True,
    )
    k5.markdown(
        render_kpi_card(
            "Avg Predicted Prob.",
            f"{avg_pred_prob:.1%}",
            f"Est. Pipeline ${expected_pipeline / 1e6:.2f}M",
        ),
        unsafe_allow_html=True,
    )
    k6.markdown(
        render_kpi_card(
            "Model ROC-AUC",
            f"{active_metrics.get('ROC-AUC', 0.0):.3f}",
            active_model_name,
        ),
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 0.8rem'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        if has_target:
            trend_df = scored_df.copy()
            trend_df["Engagement Decile"] = pd.qcut(
                trend_df["engagement_score"].rank(method="first"),
                q=10,
                labels=[f"D{i}" for i in range(1, 11)],
            )
            trend_summary = (
                trend_df.groupby("Engagement Decile", observed=True, as_index=False)
                .agg(
                    Actual_Conversion=("converted", "mean"),
                    Predicted_Conversion=("predicted_probability", "mean"),
                    Leads=("lead_id", "count"),
                )
            )
            fig_trend = go.Figure()
            fig_trend.add_trace(
                go.Scatter(
                    x=trend_summary["Engagement Decile"],
                    y=trend_summary["Actual_Conversion"],
                    mode="lines+markers",
                    name="Actual Conversion Rate",
                    line=dict(color="#22d3ee", width=3),
                    marker=dict(size=8),
                )
            )
            fig_trend.add_trace(
                go.Scatter(
                    x=trend_summary["Engagement Decile"],
                    y=trend_summary["Predicted_Conversion"],
                    mode="lines+markers",
                    name="Predicted Probability",
                    line=dict(color="#3b82f6", width=2.5, dash="dot"),
                    marker=dict(size=7),
                )
            )
            fig_trend.update_yaxes(tickformat=".0%", range=[0, 1])
            st.plotly_chart(
                apply_plotly_dark_layout(
                    fig_trend, "Lead Conversion Trends Across Engagement Deciles"
                ),
                width="stretch",
            )
        else:
            st.info("Historical `converted` target column is required for actual conversion trends.")

    with c2:
        size_summary = (
            scored_df.groupby("company_tier", as_index=False)
            .agg(
                Leads=("lead_id", "count"),
                Avg_Predicted=("predicted_probability", "mean"),
                Actual_Rate=("converted", "mean") if has_target else ("predicted_probability", "mean"),
            )
        )
        size_order = ["SMB", "Mid-Market", "Enterprise"]
        fig_size = go.Figure()
        fig_size.add_trace(
            go.Bar(
                x=size_summary["company_tier"],
                y=size_summary["Avg_Predicted"],
                name="Avg Predicted Prob.",
                marker_color="#3b82f6",
            )
        )
        if has_target:
            fig_size.add_trace(
                go.Bar(
                    x=size_summary["company_tier"],
                    y=size_summary["Actual_Rate"],
                    name="Actual Conversion Rate",
                    marker_color="#22d3ee",
                )
            )
        fig_size.update_xaxes(categoryorder="array", categoryarray=size_order)
        fig_size.update_yaxes(tickformat=".0%", range=[0, 1])
        fig_size.update_layout(barmode="group")
        st.plotly_chart(
            apply_plotly_dark_layout(fig_size, "Conversion by Company Size Tier"),
            width="stretch",
        )

    c3, c4 = st.columns(2)
    with c3:
        prio_counts = (
            scored_df["priority_category"]
            .value_counts()
            .reindex(["High potential", "Medium potential", "Low potential"], fill_value=0)
            .reset_index()
        )
        prio_counts.columns = ["Priority", "Leads"]
        fig_prio = px.pie(
            prio_counts,
            names="Priority",
            values="Leads",
            hole=0.58,
            color="Priority",
            color_discrete_map={
                "High potential": "#10b981",
                "Medium potential": "#f59e0b",
                "Low potential": "#475569",
            },
        )
        fig_prio.update_traces(textinfo="percent+label")
        st.plotly_chart(
            apply_plotly_dark_layout(fig_prio, "Lead Priority Distribution"),
            width="stretch",
        )

    with c4:
        fig_hist = px.histogram(
            scored_df,
            x="predicted_probability",
            color="priority_category",
            nbins=24,
            color_discrete_map={
                "High potential": "#10b981",
                "Medium potential": "#f59e0b",
                "Low potential": "#475569",
            },
        )
        fig_hist.add_vline(
            x=medium_threshold,
            line_dash="dash",
            line_color="#f59e0b",
            annotation_text=f"Medium ({medium_threshold:.0%})",
        )
        fig_hist.add_vline(
            x=high_threshold,
            line_dash="dash",
            line_color="#22d3ee",
            annotation_text=f"High ({high_threshold:.0%})",
        )
        fig_hist.update_xaxes(tickformat=".0%", title="Predicted Conversion Probability")
        fig_hist.update_yaxes(title="Lead Count")
        st.plotly_chart(
            apply_plotly_dark_layout(fig_hist, "Conversion Probability Distribution"),
            width="stretch",
        )

    if "lead_source" in scored_df.columns:
        source_perf = (
            scored_df.groupby("lead_source", as_index=False)
            .agg(
                Leads=("lead_id", "count"),
                Avg_Prob=("predicted_probability", "mean"),
                Conversion_Rate=("converted", "mean") if has_target else ("predicted_probability", "mean"),
            )
            .sort_values("Conversion_Rate", ascending=False)
        )
        fig_source = px.bar(
            source_perf,
            x="lead_source",
            y="Conversion_Rate",
            color="Avg_Prob",
            color_continuous_scale="Tealgrn",
            text="Leads",
        )
        fig_source.update_yaxes(tickformat=".0%", title="Conversion Rate")
        fig_source.update_xaxes(title="Lead Source")
        st.plotly_chart(
            apply_plotly_dark_layout(fig_source, "Lead Source Performance"),
            width="stretch",
        )
    else:
        st.caption(
            "Lead source performance chart activates automatically when an uploaded dataset includes a `lead_source` column."
        )


def render_lead_scoring_and_prediction(
    bundle: dict,
    scored_df: pd.DataFrame,
    active_model_name: str,
    high_threshold: float,
    medium_threshold: float,
    avg_deal_value: float,
) -> None:
    """Module 5: Lead Scoring & Conversion Prediction (Ranking Engine + Predictive Engine)."""
    st.subheader("5. Lead Scoring & Conversion Prediction")
    tab_rank, tab_predict = st.tabs(
        ["AI Lead Ranking Engine", "Single-Lead Predictive Engine"]
    )

    with tab_rank:
        f1, f2, f3, f4 = st.columns([1.3, 1.2, 1.2, 1.3])
        with f1:
            search_id = st.text_input("Search Lead ID", placeholder="e.g. LEAD-0042")
        with f2:
            selected_priorities = st.multiselect(
                "Priority Category",
                options=["High potential", "Medium potential", "Low potential"],
                default=["High potential", "Medium potential", "Low potential"],
            )
        with f3:
            demo_filter = st.selectbox(
                "Demo Request Status",
                options=["All", "Requested", "Not Requested"],
            )
        with f4:
            sort_by = st.selectbox(
                "Sort By",
                options=[
                    "predicted_probability",
                    "company_size",
                    "pricing_visits",
                    "website_visits",
                ],
                format_func=lambda c: {
                    "predicted_probability": "Predicted Probability",
                    "company_size": "Company Size",
                    "pricing_visits": "Pricing Page Visits",
                    "website_visits": "Website Visits",
                }[c],
            )

        s1, s2 = st.columns([2, 1])
        with s1:
            size_min = int(scored_df["company_size"].min())
            size_max = int(scored_df["company_size"].max())
            size_range = st.slider(
                "Company Size Filter (Employees)", size_min, size_max, (size_min, size_max)
            )
        with s2:
            ascending = st.radio("Sort Order", ["Descending", "Ascending"], horizontal=True) == "Ascending"

        view = scored_df.copy()
        if search_id.strip():
            view = view[view["lead_id"].str.contains(search_id.strip(), case=False, na=False)]
        if selected_priorities:
            view = view[view["priority_category"].isin(selected_priorities)]
        else:
            view = view.iloc[0:0]
        if demo_filter == "Requested":
            view = view[view["demo_requested"] == 1]
        elif demo_filter == "Not Requested":
            view = view[view["demo_requested"] == 0]

        view = view[
            (view["company_size"] >= size_range[0]) & (view["company_size"] <= size_range[1])
        ].sort_values(sort_by, ascending=ascending)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Matching Leads", f"{len(view):,}")
        m2.metric("High Potential", int((view["priority_category"] == "High potential").sum()))
        m3.metric("Medium Potential", int((view["priority_category"] == "Medium potential").sum()))
        m4.metric(
            "Expected Segment Pipeline",
            f"${(view['predicted_probability'].sum() * avg_deal_value):,.0f}",
        )

        table_df = pd.DataFrame(
            {
                "Lead ID": view["lead_id"],
                "Company Size": view["company_size"].astype(int),
                "Website Visits": view["website_visits"].astype(int),
                "Email Clicks": view["email_clicks"].astype(int),
                "Pricing Page Visits": view["pricing_visits"].astype(int),
                "Demo Request Status": view["demo_requested"].map(
                    {1: "Requested", 0: "Not Requested"}
                ),
                "Predicted Probability": (view["predicted_probability"] * 100).round(1),
                "Priority Category": view["priority_category"],
                "Expected Value ($)": (view["predicted_probability"] * avg_deal_value).round(0),
            }
        )

        st.dataframe(
            table_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Predicted Probability": st.column_config.ProgressColumn(
                    "Predicted Conversion Probability",
                    format="%.1f%%",
                    min_value=0.0,
                    max_value=100.0,
                ),
                "Expected Value ($)": st.column_config.NumberColumn(format="$%,.0f"),
            },
        )

        csv_bytes = table_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Export Ranked Leads (CSV)",
            data=csv_bytes,
            file_name="demandiq_ranked_leads.csv",
            mime="text/csv",
        )

    with tab_predict:
        pipeline = bundle["models"][active_model_name]
        background_df = bundle.get("background_sample")

        col_in, col_out = st.columns([1.0, 1.3])
        with col_in:
            with st.form("predictive_lead_form"):
                lead_id = st.text_input("Lead / Account ID", value="LEAD-NEW-001")
                company_size = st.slider("Company Size (Employees)", 10, 5000, 1250, step=10)
                website_visits = st.number_input("Website Visits", 0, 200, 12)
                email_clicks = st.number_input("Email Clicks", 0, 100, 4)
                pricing_visits = st.number_input("Pricing Page Visits", 0, 100, 3)
                demo_requested = st.selectbox(
                    "Demo Requested",
                    options=[1, 0],
                    format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
                )
                save_to_db = st.checkbox("Save prediction to SQLite audit log", value=True)
                submitted = st.form_submit_button("Predict Conversion Probability", type="primary")

        lead_features = {
            "company_size": int(company_size),
            "website_visits": int(website_visits),
            "email_clicks": int(email_clicks),
            "pricing_visits": int(pricing_visits),
            "demo_requested": int(demo_requested),
        }
        lead_df = pd.DataFrame([lead_features])
        prob = float(predict_dataframe(pipeline, lead_df)[0])
        priority = assign_priority(prob, high_threshold, medium_threshold)
        expected_val = prob * avg_deal_value

        if submitted and save_to_db:
            log_prediction(
                lead_id=lead_id.strip() or "LEAD-NEW",
                features=lead_features,
                probability=prob,
                priority=priority,
                model_name=active_model_name,
            )
            st.toast(f"Saved prediction for {lead_id} to SQLite.")

        with col_out:
            gauge_color = (
                "#10b981"
                if priority == "High potential"
                else ("#f59e0b" if priority == "Medium potential" else "#64748b")
            )
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100.0,
                    number={"suffix": "%", "valueformat": ".1f", "font": {"color": "#f8fafc", "size": 40}},
                    title={"text": f"{lead_id} — Predicted Conversion Probability", "font": {"color": "#cbd5e1", "size": 15}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#64748b"},
                        "bar": {"color": gauge_color},
                        "bgcolor": "rgba(15, 23, 42, 0.55)",
                        "bordercolor": "rgba(148, 163, 184, 0.25)",
                        "steps": [
                            {"range": [0, medium_threshold * 100], "color": "rgba(100, 116, 139, 0.2)"},
                            {"range": [medium_threshold * 100, high_threshold * 100], "color": "rgba(245, 158, 11, 0.16)"},
                            {"range": [high_threshold * 100, 100], "color": "rgba(16, 185, 129, 0.16)"},
                        ],
                        "threshold": {
                            "line": {"color": "#22d3ee", "width": 3},
                            "thickness": 0.8,
                            "value": high_threshold * 100,
                        },
                    },
                )
            )
            st.plotly_chart(
                apply_plotly_dark_layout(fig_gauge, height=250),
                width="stretch",
            )

            pill_cls = (
                "pill-high"
                if priority == "High potential"
                else ("pill-medium" if priority == "Medium potential" else "pill-low")
            )
            r1, r2 = st.columns(2)
            r1.markdown(
                f'<div class="section-card"><div class="kpi-label">Lead Priority</div>'
                f'<span class="priority-pill {pill_cls}">{priority}</span></div>',
                unsafe_allow_html=True,
            )
            r2.markdown(
                render_kpi_card("Expected Deal Value", f"${expected_val:,.0f}", f"Based on ${avg_deal_value:,.0f} ACV"),
                unsafe_allow_html=True,
            )

            st.markdown(
                '<div class="disclaimer-box"><strong>Probabilistic Forecast Notice:</strong> '
                "Predicted conversion probability estimates likelihood from historical behavioral patterns and "
                "<strong>is not a guarantee of conversion</strong>.</div>",
                unsafe_allow_html=True,
            )

            st.info(f"**Suggested Sales Action:** {suggested_sales_action(priority)}")

        st.divider()
        exp_df, exp_method = explain_single_lead(pipeline, lead_df, background_df)
        st.write(f"**Prediction Explanation ({exp_method})**")
        fig_exp = px.bar(
            exp_df.head(8),
            x="Contribution",
            y="Feature",
            orientation="h",
            color="Direction",
            color_discrete_map={
                "Increases Score": "#22d3ee",
                "Decreases Score": "#ef4444",
            },
        )
        fig_exp.update_yaxes(autorange="reversed", title="")
        st.plotly_chart(
            apply_plotly_dark_layout(fig_exp, "Top Feature Drivers for This Lead", height=320),
            width="stretch",
        )

        with st.expander("SQLite Prediction Audit Log (Persistent History)", expanded=False):
            history_df = fetch_recent_predictions(limit=25)
            if history_df.empty:
                st.caption("No predictions logged yet. Submit a lead above with SQLite logging enabled.")
            else:
                st.dataframe(history_df, width="stretch", hide_index=True)
                if st.button("Clear SQLite Prediction History"):
                    clear_prediction_history()
                    st.rerun()


def render_ml_laboratory(bundle: dict, raw_df: pd.DataFrame) -> None:
    """Machine Learning Laboratory."""
    st.subheader("Machine Learning Laboratory — Model Benchmarking & Cross-Validation")

    top_l, top_r = st.columns([3, 1])
    with top_l:
        st.caption(
            "Pipeline: Stratified 80/20 Train-Test Split • 5-Fold Stratified Cross-Validation • "
            "Median/Mode Imputation • StandardScaler • OneHotEncoder • Engineered Intent Features • Seed=42"
        )
    with top_r:
        if st.button("Re-run Training & CV", type="primary"):
            with st.spinner("Training Logistic Regression, Random Forest, and Decision Tree..."):
                train_and_benchmark(raw_df, persist_db=True)
                st.cache_resource.clear()
            st.success("All models retrained and benchmarked.")
            st.rerun()

    comp_df = pd.DataFrame(bundle["model_comparison"])
    st.dataframe(
        comp_df,
        width="stretch",
        hide_index=True,
        column_config={
            "ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
            "Accuracy": st.column_config.NumberColumn(format="%.4f"),
            "Precision": st.column_config.NumberColumn(format="%.4f"),
            "Recall": st.column_config.NumberColumn(format="%.4f"),
            "F1 Score": st.column_config.NumberColumn(format="%.4f"),
            "CV ROC-AUC (Mean)": st.column_config.NumberColumn(format="%.4f"),
            "CV ROC-AUC (Std)": st.column_config.NumberColumn(format="%.4f"),
        },
    )

    c_roc, c_cm = st.columns(2)
    with c_roc:
        fig_roc = go.Figure()
        colors = ["#22d3ee", "#3b82f6", "#a855f7"]
        for idx, (m_name, vals) in enumerate(bundle["roc_curves"].items()):
            fig_roc.add_trace(
                go.Scatter(
                    x=vals["fpr"],
                    y=vals["tpr"],
                    mode="lines",
                    name=f"{m_name} (AUC={vals['roc_auc']:.3f})",
                    line=dict(color=colors[idx % len(colors)], width=2.5),
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Baseline",
                line=dict(color="#64748b", dash="dash"),
            )
        )
        fig_roc.update_xaxes(title="False Positive Rate")
        fig_roc.update_yaxes(title="True Positive Rate")
        st.plotly_chart(
            apply_plotly_dark_layout(fig_roc, "Holdout ROC Curve Comparison"),
            width="stretch",
        )

    with c_cm:
        inspect_model = st.selectbox(
            "Inspect Confusion Matrix & Feature Importance",
            options=list(bundle["models"].keys()),
            index=list(bundle["models"].keys()).index(bundle["best_model_name"]),
        )
        cm = np.array(bundle["confusion_matrices"][inspect_model])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Predicted: 0", "Predicted: 1"],
            y=["Actual: 0", "Actual: 1"],
            color_continuous_scale="Blues",
        )
        st.plotly_chart(
            apply_plotly_dark_layout(fig_cm, f"Confusion Matrix — {inspect_model}", height=300),
            width="stretch",
        )

    imp_df = pd.DataFrame(bundle["feature_importances"][inspect_model])
    fig_imp = px.bar(
        imp_df.head(10),
        x="Importance (%)",
        y="Feature",
        orientation="h",
        color="Importance (%)",
        color_continuous_scale="Teal",
    )
    fig_imp.update_yaxes(autorange="reversed", title="")
    st.plotly_chart(
        apply_plotly_dark_layout(
            fig_imp,
            f"Global Feature Importance ({inspect_model}) • SHAP Active: {bundle.get('shap_available', False)}",
            height=340,
        ),
        width="stretch",
    )


NAV_MODULES = [
    "Executive Overview",
    "1. Account Intelligence",
    "2. Buyer Intent Analysis",
    "3. Firmographic Intelligence",
    "4. Technographic Intelligence",
    "5. Lead Scoring & Conversion Prediction",
    "6. Account-Level Scoring & Ranking",
    "7. AI Recommendation Engine",
    "8. Customer Segmentation",
    "9. Advertising & Campaign Optimization",
    "10. Explainable AI (SHAP)",
    "11. A/B Testing & Experimentation",
    "12. Model Monitoring & Data Drift",
    "Machine Learning Laboratory",
]


def main() -> None:
    try:
        bundle = get_model_bundle()
    except Exception as exc:
        st.error(f"Failed to load or train ML models: {exc}")
        st.stop()

    default_df = get_default_dataset()

    with st.sidebar:
        st.markdown("### 💠 DEMANDIQ AI")
        st.caption("B2B GTM & Predictive Revenue Intelligence")

        module = st.selectbox("Platform Module", options=NAV_MODULES)

        st.divider()
        model_names = list(bundle["models"].keys())
        default_idx = model_names.index(bundle["best_model_name"])
        active_model_name = st.selectbox(
            "Active Scoring Model",
            options=model_names,
            index=default_idx,
        )

        high_pct = st.slider("High Potential Threshold (%)", 50, 95, 70, step=5)
        medium_pct = st.slider(
            "Medium Potential Threshold (%)", 15, high_pct - 5, 40, step=5
        )
        high_threshold = high_pct / 100.0
        medium_threshold = medium_pct / 100.0

        avg_deal_value = st.number_input(
            "Average Deal Size ($)", min_value=1000, max_value=500000, value=25000, step=1000
        )

        st.divider()
        uploaded_file = st.file_uploader(
            "Upload Custom Leads CSV (Optional)",
            type=["csv"],
            help="Supports company_size, website_visits, email_clicks, pricing_visits, demo_requested, and optional lead_source / converted.",
        )

    if uploaded_file is not None:
        try:
            active_df = pd.read_csv(uploaded_file)
            missing = [c for c in BASE_FEATURES if c not in active_df.columns]
            if missing:
                st.error(f"Uploaded CSV missing required columns: {', '.join(missing)}")
                st.stop()
        except Exception as exc:
            st.error(f"Could not read uploaded CSV: {exc}")
            st.stop()
    else:
        active_df = default_df

    if active_df.empty:
        st.error("No dataset available. Run `python notebooks/analysis.py` to generate `data/leads.csv`.")
        st.stop()

    active_pipeline = bundle["models"][active_model_name]
    scored_df = prepare_scored_leads(
        active_df, active_pipeline, high_threshold, medium_threshold
    )
    metrics_lookup = {r["Model"]: r for r in bundle["model_comparison"]}
    active_metrics = metrics_lookup.get(active_model_name, {})

    st.markdown(
        f"""
<div class="demandiq-header">
    <div class="demandiq-eyebrow">DEMANDIQ AI • B2B PREDICTIVE GTM INTELLIGENCE</div>
    <h1 class="demandiq-title">Intelligent B2B Lead Scoring & Revenue Prediction</h1>
    <p class="demandiq-subtitle">Active Model: <strong>{active_model_name}</strong> (Holdout ROC-AUC {active_metrics.get('ROC-AUC', 0.0):.3f}) • Thresholds: High ≥ {high_threshold:.0%}, Medium ≥ {medium_threshold:.0%}</p>
</div>
""",
        unsafe_allow_html=True,
    )

    if module == "Executive Overview":
        render_executive_overview(
            scored_df,
            active_model_name,
            active_metrics,
            high_threshold,
            medium_threshold,
            avg_deal_value,
        )
    elif module == "1. Account Intelligence":
        render_account_intelligence(
            scored_df, high_threshold, medium_threshold, avg_deal_value
        )
    elif module == "2. Buyer Intent Analysis":
        render_buyer_intent(scored_df)
    elif module == "3. Firmographic Intelligence":
        render_firmographic_intelligence(scored_df)
    elif module == "4. Technographic Intelligence":
        render_technographic_intelligence(scored_df)
    elif module == "5. Lead Scoring & Conversion Prediction":
        render_lead_scoring_and_prediction(
            bundle,
            scored_df,
            active_model_name,
            high_threshold,
            medium_threshold,
            avg_deal_value,
        )
    elif module == "6. Account-Level Scoring & Ranking":
        render_account_scoring(
            scored_df, high_threshold, medium_threshold, avg_deal_value
        )
    elif module == "7. AI Recommendation Engine":
        render_recommendation_engine(scored_df, active_pipeline)
    elif module == "8. Customer Segmentation":
        render_customer_segmentation(scored_df)
    elif module == "9. Advertising & Campaign Optimization":
        render_campaign_optimization(scored_df, avg_deal_value)
    elif module == "10. Explainable AI (SHAP)":
        render_explainable_ai_shap(bundle, active_model_name, active_df)
    elif module == "11. A/B Testing & Experimentation":
        render_ab_testing(scored_df)
    elif module == "12. Model Monitoring & Data Drift":
        render_model_monitoring(bundle, active_model_name, active_df)
    else:
        render_ml_laboratory(bundle, default_df if not default_df.empty else active_df)


if __name__ == "__main__":
    main()
