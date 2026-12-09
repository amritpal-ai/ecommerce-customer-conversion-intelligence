"""
Customer Conversion Intelligence

    streamlit run app.py

This file contains ONLY the user interface.
    engine/     data preparation, statistics, machine learning, dataset catalogue
    ui/         theme, cards and chart styling
    datasets/   the CSV files offered on the start screen
    docs/       explanations (how results are generated, definitions, viva prep)
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from engine import config as C
from engine import data as D
from engine import datasets as DS
from engine import models as M
from ui import theme as T

st.set_page_config(
    page_title="Customer Conversion Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
T.inject_css()

fmt_pct, fmt_money = D.fmt_pct, D.fmt_money
BASE_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------- cached work
list_datasets = st.cache_data(show_spinner=False, ttl=30)(DS.list_datasets)
prepare_cached = st.cache_data(show_spinner=False)(D.prepare)
evaluate_models = st.cache_data(show_spinner=False)(M.evaluate_models)
inspect_model = st.cache_data(show_spinner=False)(M.inspect_model)
fit_final_model = st.cache_resource(show_spinner=False)(M.fit_final_model)


@st.cache_data(show_spinner=False)
def read_dataset(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def read_upload(name: str, content: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(content))


# ---------------------------------------------------------------- session state
ss = st.session_state
ss.setdefault("dataset_choice", None)
ss.setdefault("uploader_key", 0)


def choose_dataset(name: str):
    ss["dataset_choice"] = name


def reset_dataset():
    ss["dataset_choice"] = None
    ss["uploader_key"] += 1


# ================================================================
# SIDEBAR
# ================================================================
catalogue = list_datasets(str(BASE_DIR))
names = [d["name"] for d in catalogue]

with st.sidebar:
    T.brand("📊 Conversion Intelligence")
    st.selectbox(
        "Dataset", names, index=None, placeholder="Select a dataset", key="dataset_choice",
    )
    uploaded = st.file_uploader(
        "Or upload a CSV", type=["csv"], key=f"upload_{ss['uploader_key']}",
    )
    model_choice = st.radio(
        "Model choice", ["Simplest top performer", "Highest accuracy"],
        help="Simplest top performer: among models whose accuracy is statistically tied with "
             "the best, use the simplest one. Highest accuracy: use the top score, even if the "
             "lead is within the margin of error.",
    )


# ================================================================
# START SCREEN (nothing is assumed: the user picks a dataset)
# ================================================================
def start_screen():
    T.hero(
        "Customer Conversion Intelligence",
        "Choose a dataset to see which products keep customers coming back, which "
        "behaviours signal a high-value customer, and a live customer-value predictor.",
        [f"{len(catalogue)} datasets available", "Or upload your own CSV"],
        eyebrow="E-COMMERCE ANALYTICS",
    )
    st.markdown("##### Choose a dataset")
    for start in range(0, len(catalogue), 3):
        cols = st.columns(3)
        for offset, item in enumerate(catalogue[start:start + 3]):
            with cols[offset]:
                T.dataset_card(item["name"], item["description"], item["rows"], item["synthetic"])
                st.button(
                    "Analyze dataset →", key=f"pick_{item['file']}", use_container_width=True,
                    on_click=choose_dataset, args=(item["name"],),
                )


# ---------------------------------------------------------------- resolve source
dataset_name, dataset_desc, synthetic = None, "", False

if uploaded is not None:
    raw_df = read_upload(uploaded.name, uploaded.getvalue())
    dataset_name, dataset_desc = uploaded.name, "Uploaded dataset"
elif ss["dataset_choice"]:
    item = next((d for d in catalogue if d["name"] == ss["dataset_choice"]), None)
    if item is None:
        reset_dataset()
        st.rerun()
    raw_df = read_dataset(item["path"], item["mtime"])
    dataset_name, dataset_desc, synthetic = item["name"], item["description"], item["synthetic"]
else:
    start_screen()
    st.stop()

try:
    P = prepare_cached(raw_df)
except Exception as exc:  # noqa: BLE001
    T.hero("Dataset could not be analysed", str(exc), [])
    st.button("← Choose another dataset", on_click=reset_dataset)
    st.stop()

data, tx, cohort, product_table = P.data, P.tx, P.cohort, P.product_table
X, y, groups, spec = P.X, P.y, P.groups, P.spec
threshold = P.spend_threshold

with st.spinner(f"Analyzing {dataset_name}…"):
    eval_table = evaluate_models(X, y, spec.numeric, spec.categorical)
    sel = M.select_model(eval_table, prefer="highest" if model_choice == "Highest accuracy" else "simplest")
    selected_model = sel["selected"]
    baseline_acc = sel["baseline_accuracy"]
    selected_row = sel["selected_row"]
    selected_details = inspect_model(X, y, groups, selected_model, spec.numeric, spec.categorical)

importance_sel = selected_details["importance"]
top_feature = importance_sel.iloc[-1]["Feature"]
top_feature_name = C.FEATURE_DISPLAY[top_feature]
lift_sel = selected_row["CV accuracy"] - baseline_acc

recommended = product_table.loc[product_table["Revenue"].idxmax(), "Product"]
recommended_row = product_table.set_index("Product").loc[recommended]


def lift_tone(lift: float):
    return "good" if lift >= 0.05 else ("bad" if lift <= 0 else None)


def lift_text(lift: float) -> str:
    return f"{lift * 100:+.0f} pts vs guessing" if lift > 0 else "no better than guessing"


# ================================================================
# HEADER
# ================================================================
date_range = (
    f"{tx['Date'].min():%b %Y} – {tx['Date'].max():%b %Y}" if tx["Date"].notna().any() else ""
)
head_l, head_r = st.columns([6, 1])
with head_l:
    T.hero(
        dataset_name, dataset_desc,
        [f"{len(data):,} customers", f"{len(tx):,} transactions", date_range,
         "Synthetic sample" if synthetic else "",
         f"{P.skipped:,} unreadable rows skipped" if P.skipped else ""],
    )
with head_r:
    T.spacer(26)
    st.button("⇄ Switch dataset", on_click=reset_dataset, use_container_width=True)

tab_overview, tab_products, tab_insights, tab_model, tab_predict = st.tabs(
    ["Overview", "Products", "Insights", "Model", "Predict"]
)


# ================================================================
# OVERVIEW
# ================================================================
with tab_overview:
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        T.kpi("Customers", f"{len(data):,}", f"{data['Customer ID'].nunique():,} unique IDs")
    with k2:
        T.kpi("Revenue", fmt_money(P.total_revenue), f"{len(tx):,} transactions")
    with k3:
        T.kpi(
            "90-day retention", fmt_pct(P.overall_retention[90]),
            f"{fmt_pct(P.overall_retention[30], 0)} come back within 30 days",
        )
    with k4:
        T.kpi("Prediction accuracy", fmt_pct(selected_row["CV accuracy"]),
              lift_text(lift_sel), tone=lift_tone(lift_sel))

    T.spacer()
    left, right = st.columns([1, 1.25])

    with left:
        with st.container(border=True):
            T.chart_title("Revenue by product", "Share of total revenue")
            fig = px.pie(
                product_table, names="Product", values="Revenue", hole=0.62,
                color_discrete_sequence=T.PALETTE,
            )
            fig.update_traces(textinfo="percent", textfont_size=13)
            st.plotly_chart(T.style_fig(fig, 300), use_container_width=True)

    with right:
        with st.container(border=True):
            T.chart_title("How quickly customers come back", "Cumulative % who bought again")
            fig = px.line(
                D.repurchase_curve(cohort), x="Days since first purchase",
                y="Customers who repurchased (%)", color="Product",
                color_discrete_sequence=T.PALETTE,
            )
            for trace in fig.data:
                trace.line.width = 4 if trace.name == "All products" else 2
                if trace.name == "All products":
                    trace.line.dash = "dash"
            fig.update_yaxes(range=[0, 100], title_text="")
            st.plotly_chart(T.style_fig(fig, 300), use_container_width=True)

    i1, i2, i3 = st.columns(3)
    with i1:
        T.insight(
            "🏆", "Top product",
            f"<b>{T.esc(recommended)}</b> brings in <b>{fmt_pct(recommended_row['Revenue share'])}</b> "
            f"of revenue, with an average order of {fmt_money(recommended_row['Avg order value'])}.",
        )
    with i2:
        T.insight(
            "⚡", "Strongest signal",
            f"<b>{T.esc(top_feature_name)}</b> is the strongest signal of customer value in "
            "this dataset.",
        )
    with i3:
        T.insight(
            "🎯", "Customer value",
            f"High-value customers spend more than <b>{fmt_money(threshold)}</b> in total. "
            f"They are identified with <b>{fmt_pct(selected_row['CV accuracy'], 0)}</b> "
            f"accuracy (guessing: {fmt_pct(baseline_acc, 0)}).",
        )


# ================================================================
# PRODUCTS
# ================================================================
with tab_products:
    options = product_table["Product"].tolist()
    c_pick, c_win = st.columns([1, 1.2])
    with c_pick:
        product = st.selectbox("Product", options, index=options.index(recommended))
    with c_win:
        window = st.radio(
            "Retention window", list(C.RETENTION_WINDOWS),
            index=len(C.RETENTION_WINDOWS) - 1,
            format_func=lambda w: f"{w} days", horizontal=True,
        )

    row = product_table.set_index("Product").loc[product]
    story = D.retention_story(product_table, cohort, product, window)

    if product == recommended:
        T.pills(("Top revenue product", "good"))

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        T.kpi("Revenue share", fmt_pct(row["Revenue share"]), f"{fmt_money(row['Revenue'])} total")
    with m2:
        T.kpi("Avg order value", fmt_money(row["Avg order value"]), f"{int(row['Orders']):,} orders")
    with m3:
        delta = (story["rate"] - story["overall"]) * 100 if story["n"] else None
        T.kpi(
            f"{window}-day retention", fmt_pct(story["rate"]),
            f"{delta:+.1f} pts vs all products" if delta is not None else None,
            tone=None if delta is None else ("good" if delta >= 0 else "bad"),
        )
    with m4:
        med = row["Median days to repurchase"]
        T.kpi("Median days to repurchase", "n/a" if pd.isna(med) else f"{med:.0f} days",
              f"{int(row['Cohort n']):,} first-time buyers")

    T.spacer()
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            T.chart_title("Retention by product", f"Customers who bought again within {window} days")
            ret_col = f"Retention {window}d"
            bars = product_table[["Product", ret_col]].copy()
            bars["Retention (%)"] = bars[ret_col] * 100
            bars["Focus"] = np.where(bars["Product"] == product, "Selected", "Other")
            fig = px.bar(
                bars, x="Product", y="Retention (%)", color="Focus",
                color_discrete_map={"Selected": T.PRIMARY, "Other": T.MUTED},
            )
            fig.update_traces(texttemplate="%{y:.0f}%", textposition="outside")
            fig.update_yaxes(range=[0, 110], title_text="")
            fig.update_xaxes(title_text="")
            st.plotly_chart(T.style_fig(fig, 300, legend=False), use_container_width=True)

    with b:
        with st.container(border=True):
            T.chart_title("Repurchase curve", "Cumulative % who bought again by day")
            fig = px.line(
                D.repurchase_curve(cohort), x="Days since first purchase",
                y="Customers who repurchased (%)", color="Product",
                color_discrete_sequence=T.PALETTE,
            )
            for trace in fig.data:
                if trace.name == product:
                    trace.line.width = 5
                elif trace.name == "All products":
                    trace.line.width = 2
                    trace.line.dash = "dash"
                else:
                    trace.line.width = 2
            fig.add_vline(x=window, line_dash="dot", annotation_text=f"{window}d")
            fig.update_yaxes(range=[0, 100], title_text="")
            st.plotly_chart(T.style_fig(fig, 300), use_container_width=True)

    T.callout(
        f"<b>{fmt_pct(story['rate'])}</b> of customers whose first purchase was "
        f"<b>{T.esc(product)}</b> bought again within {window} days "
        f"(95% CI {fmt_pct(story['ci_low'], 0)}–{fmt_pct(story['ci_high'], 0)}, n = {story['n']:,}), "
        f"versus {fmt_pct(story['overall'])} across all products."
    )

    with st.expander("Compare all products"):
        table = pd.DataFrame(
            {
                "Product": product_table["Product"],
                "Buyers": product_table["Buyers"],
                "Revenue": product_table["Revenue"].map(fmt_money),
                "Share": product_table["Revenue share"].map(fmt_pct),
                "Avg order": product_table["Avg order value"].map(fmt_money),
                "First-purchase n": product_table["Cohort n"],
                **{f"{w}d": product_table[f"Retention {w}d"].map(fmt_pct) for w in C.RETENTION_WINDOWS},
                "Median days": product_table["Median days to repurchase"].map(
                    lambda v: "n/a" if pd.isna(v) else f"{v:.0f}"
                ),
            }
        )
        st.dataframe(table, use_container_width=True, hide_index=True)


# ================================================================
# INSIGHTS
# ================================================================
def chi_card(title: str, categories: pd.Series):
    res = D.chi_square_test(categories, y)
    with st.container(border=True):
        T.chart_title(title, "Customers by value segment")
        if res is None:
            st.caption("Not enough categories to compare.")
            return
        significant = res["p"] < 0.05
        badges = [
            ("Significant link" if significant else "No significant link",
             "good" if significant else "neutral"),
            (f"p = {res['p']:.4f}" if res["p"] >= 0.0001 else "p < 0.0001", "neutral"),
            (f"Cramér's V = {res['v']:.2f}", "neutral"),
        ]
        if res["low_cells"]:
            badges.append(("Small groups", "neutral"))
        T.pills(*badges)
        long = (
            res["table"].rename(columns=C.TARGET_LABELS)
            .reset_index().melt(id_vars="Group", var_name="Customer value", value_name="Customers")
        )
        fig = px.bar(
            long, x="Group", y="Customers", color="Customer value", barmode="group",
            color_discrete_map=T.VALUE_COLORS,
        )
        fig.update_xaxes(title_text="")
        st.plotly_chart(T.style_fig(fig, 280), use_container_width=True)


def input_screening_card():
    screen = D.screen_inputs(data, y, spec)
    if screen.empty:
        return
    importance = importance_sel.set_index("Feature")["Accuracy drop"]
    screen["Model importance"] = screen["Input"].map(importance)
    screen["Label"] = screen["Input"].map(C.FEATURE_DISPLAY)
    screen["Result"] = np.where(screen["Significant"], "Significant", "Not significant")

    with st.container(border=True):
        T.chart_title("Do the model's inputs matter?",
                      "Each input tested against customer value (effect size: 0 = none, 1 = perfect)")
        badges = [(f"{int(screen['Significant'].sum())} of {len(screen)} inputs significant", "good")]
        if screen.iloc[0]["Input"] == top_feature:
            badges.append(("Strongest input matches the model", "neutral"))
        T.pills(*badges)

        fig = px.bar(
            screen.sort_values("Effect size"), x="Effect size", y="Label", orientation="h",
            color="Result",
            color_discrete_map={"Significant": T.ACCENT, "Not significant": T.MUTED},
        )
        fig.update_yaxes(title_text="")
        fig.update_xaxes(title_text="", range=[0, 1])
        st.plotly_chart(T.style_fig(fig, 60 + 38 * len(screen)), use_container_width=True)

        with st.expander("Test details"):
            details_table = pd.DataFrame(
                {
                    "Input": screen["Label"],
                    "Test": screen["Test"],
                    "p-value": screen["p"].map(lambda v: "< 0.0001" if v < 0.0001 else f"{v:.4f}"),
                    "Adjusted p (Holm)": screen["p adjusted"].map(
                        lambda v: "< 0.0001" if v < 0.0001 else f"{v:.4f}"
                    ),
                    "Effect size": screen["Effect size"].map(lambda v: f"{v:.2f}"),
                    "Pattern": screen["Pattern"],
                    "Model importance": screen["Model importance"].map(lambda v: f"{v:.3f}"),
                }
            )
            st.dataframe(details_table, use_container_width=True, hide_index=True)


with tab_insights:
    input_screening_card()
    T.spacer()
    st.markdown("##### Segment associations")
    c1, c2 = st.columns(2)
    with c1:
        chi_card("First product vs customer value", data["Entry_Product"])
    with c2:
        chi_card("Gender vs customer value", data["Gender"])

    if "Location" in spec.categorical:
        T.spacer()
        chi_card("Location vs customer value", data["Location"])

    T.spacer()
    with st.container(border=True):
        T.chart_title("Time on Site vs total spend", "Dashed line = high-value threshold")
        fig = px.scatter(
            data, x="Time on Site", y="Purchase_Total", color="Customer value",
            color_discrete_map=T.VALUE_COLORS, hover_data=["Age", "Gender", "Entry_Product"],
            labels={"Purchase_Total": f"Total spend ({C.CURRENCY})"},
        )
        fig.update_traces(marker=dict(size=9, opacity=0.8))
        fig.add_hline(y=threshold, line_dash="dash", annotation_text=f"{fmt_money(threshold)}")
        st.plotly_chart(T.style_fig(fig, 360), use_container_width=True)


# ================================================================
# MODEL
# ================================================================
with tab_model:
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        T.kpi("Target", "High-value customer", f"spend > {fmt_money(threshold)}", small=True)
    with s2:
        T.kpi("Inputs", f"{len(spec.all)} features",
              ", ".join(C.FEATURE_DISPLAY[f] for f in spec.all), small=True)
    with s3:
        T.kpi("Validation", f"{C.CV_SPLITS}-fold × {C.CV_REPEATS}", "+ 80/20 hold-out", small=True)
    with s4:
        T.kpi("Model", selected_model,
              "highest accuracy" if sel["prefer"] == "highest" else "simplest top performer", small=True)

    T.spacer()
    with st.container(border=True):
        best_name = sel["best_mean_model"]
        subtitle = "Cross-validated accuracy (error bars = ±1 SD)"
        if best_name != selected_model and selected_model in sel["tied"]:
            subtitle = (
                f"{selected_model} is within the margin of error of {best_name} "
                f"(±{sel['one_se'] * 100:.1f} pts) and simpler, so it is used"
            )
        T.chart_title("Model comparison", subtitle)
        ordered = eval_table.sort_values("CV accuracy", ascending=False).copy()
        ordered["CV accuracy (%)"] = ordered["CV accuracy"] * 100
        ordered["SD (%)"] = ordered["CV accuracy SD"] * 100
        ordered["Role"] = np.select(
            [
                ordered["Model"] == selected_model,
                ordered["Model"] == C.BASELINE_NAME,
                ordered["Model"] == best_name,
            ],
            ["Selected", "Baseline", "Highest score"],
            default="Candidate",
        )
        fig = px.bar(
            ordered, x="Model", y="CV accuracy (%)", error_y="SD (%)", color="Role",
            color_discrete_map={
                "Selected": T.PRIMARY, "Highest score": T.ACCENT,
                "Candidate": T.MUTED, "Baseline": "#2A3140",
            },
        )
        fig.update_traces(
            texttemplate="%{y:.0f}%", textposition="inside",
            insidetextanchor="start", textfont_color="#FFFFFF",
        )
        fig.update_xaxes(title_text="")
        fig.update_yaxes(range=[0, 100], title_text="")
        st.plotly_chart(T.style_fig(fig, 320), use_container_width=True)

    model_names = sel["model_names"]
    h1, h2 = st.columns([2, 1])
    with h1:
        st.markdown("##### Model output")
    with h2:
        inspect_name = st.selectbox(
            "Inspect model", model_names, index=model_names.index(selected_model),
            label_visibility="collapsed",
        )

    cur = eval_table.set_index("Model").loc[inspect_name]
    details = inspect_model(X, y, groups, inspect_name, spec.numeric, spec.categorical)
    cur_lift = cur["CV accuracy"] - baseline_acc

    q1, q2, q3, q4 = st.columns(4)
    with q1:
        T.kpi("Accuracy", fmt_pct(cur["CV accuracy"]), lift_text(cur_lift), tone=lift_tone(cur_lift))
    with q2:
        T.kpi("ROC-AUC", f"{cur['CV ROC-AUC']:.2f}", "ranking quality (0.5 = chance)")
    with q3:
        T.kpi("Precision", fmt_pct(cur["CV precision"]), "flagged high-value who truly are")
    with q4:
        T.kpi("Recall", fmt_pct(cur["CV recall"]), "true high-value customers found")

    st.caption(
        f"Training accuracy {fmt_pct(cur['Train accuracy'], 0)} · hold-out {fmt_pct(cur['Hold-out accuracy'], 0)} "
        f"({len(details['holdout']):,} unseen records) · group-aware CV {fmt_pct(details['group_accuracy'], 0)}"
    )

    d1, d2 = st.columns(2)
    with d1:
        with st.container(border=True):
            T.chart_title("Confusion matrix", "Every customer predicted by a model that never saw them")
            cm_df = pd.DataFrame(
                details["confusion"],
                index=["Actual: Standard", "Actual: High"],
                columns=["Predicted: Standard", "Predicted: High"],
            )
            fig = px.imshow(cm_df, text_auto=True, color_continuous_scale=[[0, "#1B2230"], [1, T.PRIMARY]])
            fig.update_layout(coloraxis_showscale=False)
            fig.update_traces(textfont_size=22)
            st.plotly_chart(T.style_fig(fig, 300, legend=False), use_container_width=True)
    with d2:
        with st.container(border=True):
            T.chart_title("What drives the prediction", "Accuracy lost when each input is shuffled")
            imp = details["importance"].copy()
            imp["Input"] = imp["Feature"].map(C.FEATURE_DISPLAY)
            fig = px.bar(imp, x="Accuracy drop", y="Input", orientation="h",
                         color_discrete_sequence=[T.PRIMARY])
            fig.update_yaxes(title_text="")
            fig.update_xaxes(title_text="")
            st.plotly_chart(T.style_fig(fig, 300, legend=False), use_container_width=True)

    with st.expander("Predictions on unseen hold-out customers"):
        ho = details["holdout"].copy()
        ho.insert(0, "Customer ID", data.loc[ho.index, "Customer ID"])
        ho["P(high value)"] = ho["P(high value)"].map(fmt_pct)
        ho["Correct"] = ho["Correct"].map({True: "✅", False: "❌"})
        ho = ho.rename(columns={f: C.FEATURE_DISPLAY[f] for f in spec.all})
        st.dataframe(ho, use_container_width=True, hide_index=True)

    with st.expander("Full metrics table"):
        full = pd.DataFrame(
            {
                "Model": ordered["Model"],
                "Accuracy": [f"{a * 100:.1f}% ± {s * 100:.1f}%" for a, s in zip(ordered["CV accuracy"], ordered["CV accuracy SD"])],
                "Hold-out": ordered["Hold-out accuracy"].map(fmt_pct),
                "Training": ordered["Train accuracy"].map(fmt_pct),
                "Precision": ordered["CV precision"].map(fmt_pct),
                "Recall": ordered["CV recall"].map(fmt_pct),
                "F1": ordered["CV F1"].map(fmt_pct),
                "ROC-AUC": ordered["CV ROC-AUC"].map(lambda v: f"{v:.2f}"),
            }
        )
        st.dataframe(full, use_container_width=True, hide_index=True)


# ================================================================
# PREDICT
# ================================================================
with tab_predict:
    final_model = fit_final_model(X, y, selected_model, spec.numeric, spec.categorical)
    live = {}

    left, right = st.columns([1.15, 1])

    with left:
        with st.container(border=True):
            T.chart_title("Customer profile", "Adjust the inputs to simulate a customer")
            col_beh, col_prof = st.columns(2)

            with col_beh:
                st.markdown("**Behaviour**")
                for feature in spec.numeric:
                    label = C.FEATURE_DISPLAY[feature]
                    series = pd.to_numeric(data[feature], errors="coerce").dropna()
                    lo, hi, mid = float(series.min()), float(series.max()), float(series.median())
                    if lo == hi:
                        live[feature] = lo
                        st.caption(f"{label}: {lo:g} (constant in this dataset)")
                    elif feature in C.INTEGER_FEATURES:
                        live[feature] = st.slider(
                            label, int(lo), int(hi), int(round(mid)), 1, key=f"live_{feature}"
                        )
                    else:
                        live[feature] = st.slider(label, lo, hi, mid, 0.5, key=f"live_{feature}")

            with col_prof:
                st.markdown("**Profile**")
                for feature in spec.categorical:
                    label = C.FEATURE_DISPLAY[feature]
                    values = sorted(data[feature].astype(str).unique().tolist())
                    if "Not recorded" in values:
                        values = [v for v in values if v != "Not recorded"] + ["Not recorded"]
                    live[feature] = st.selectbox(label, values or ["Unknown"], key=f"live_{feature}")

    live_df = pd.DataFrame([live], columns=spec.all)
    prob = float(final_model.predict_proba(live_df)[0, 1])
    is_high = prob > 0.5

    with right:
        with st.container(border=True):
            T.chart_title("Predicted customer value",
                          f"High value = total spend above {fmt_money(threshold)}")
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    number={"suffix": "%", "font": {"size": 46}},
                    gauge={
                        "axis": {"range": [0, 100], "tickwidth": 0},
                        "bar": {"color": T.ACCENT if is_high else T.WARN},
                        "bgcolor": "rgba(255,255,255,0.04)",
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, 50], "color": "rgba(245,158,11,0.12)"},
                            {"range": [50, 100], "color": "rgba(45,212,191,0.12)"},
                        ],
                        "threshold": {"line": {"color": "white", "width": 3}, "thickness": 0.8, "value": 50},
                    },
                )
            )
            st.plotly_chart(T.style_fig(gauge, 270, legend=False), use_container_width=True)
            if is_high:
                T.callout(
                    f"<b>Likely high-value customer</b> · {prob * 100:.0f}% probability",
                    "good",
                )
            else:
                T.callout(
                    f"<b>Likely standard-value customer</b> · {prob * 100:.0f}% probability",
                    "warn",
                )


T.footer(f"{dataset_name} · {len(data):,} customers analysed")
