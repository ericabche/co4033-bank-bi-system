"""Page: Fraud – owner: Jimmy B (Task 3)
Fraud model quality, risk threshold and high-risk transactions.
Reads from MongoDB collections (made by jobs/04_fraud_model.py, see docs/TASKS.md):
  fraud_metrics, fraud_alerts, fraud_thresholds, fraud_models

Layout of the page (top to bottom):
  1. Model performance  – KPI cards that follow the threshold slider
  2. Risk threshold     – precision and recall for every threshold
  3. Score distribution – scores of the high-risk transactions, fraud vs. not fraud
  4. Model comparison   – GBT against Logistic Regression
  5. High-risk transactions – filtered table with CSV download

Interactive features: threshold slider, year filter, channel filter,
minimum amount, "confirmed fraud only" toggle, CSV download.
"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from db import load, year_filter
import assistant   # AI analyst box (dashboard/assistant.py)

st.set_page_config(page_title="Bank BI – Fraud", page_icon=":bank:", layout="wide")

# ---------------------------------------------------------------- settings
# Same blue and orange as on the Overview page. The colour follows the meaning:
# orange is always "fraud" (or recall = share of fraud found), blue the other one.
BLUE, ORANGE = "#2a78d6", "#eb6834"
LABEL_COLORS = {"Not fraud": BLUE, "Fraud": ORANGE}
CHANNEL_ORDER = ["Chip", "Swipe", "Online"]


# ---------------------------------------------------------------- helpers
def style(fig: go.Figure, height: int = 320) -> go.Figure:
    """Common look for all charts on the page (same as the Overview page)."""
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        barcornerradius=4,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridwidth=0.5)
    return fig


def f1_of(precision, recall):
    """F1 score: the balance between precision and recall (0 to 1, higher is better)."""
    total = precision + recall
    return (2 * precision * recall / total).where(total > 0, 0.0) if hasattr(total, "where") \
        else (2 * precision * recall / total if total > 0 else 0.0)


def at_threshold(thresholds: pd.DataFrame, value: float) -> pd.Series:
    """The row of fraud_thresholds that is closest to the chosen threshold."""
    return thresholds.loc[(thresholds.threshold - value).abs().idxmin()]


# ---------------------------------------------------------------- data
st.title("Fraud")
st.caption("How well the fraud model works, and which transactions it rates as high risk. "
           "The model is tested on transactions from 2018 and later, which it has never seen. "
           "The threshold is chosen on 2017 data, not on the test set. For: fraud analysts.")
ai_slot = assistant.slot()   # filled at the end of the page, when all numbers are known

# One row with the evaluation of the main model (GBT). Stop if the job has not run yet.
metrics_df = load("fraud_metrics")
if metrics_df.empty:
    st.stop()
metrics = metrics_df.iloc[0]

alerts_all = load("fraud_alerts")
thresholds = load("fraud_thresholds")   # may be empty with demo data
models = load("fraud_models")           # may be empty with demo data
if not thresholds.empty:
    thresholds = thresholds.sort_values("threshold").reset_index(drop=True)
    thresholds["f1"] = f1_of(thresholds.precision, thresholds.recall)
if not models.empty:
    models["f1"] = f1_of(models.precision, models.recall)

# ---------------------------------------------------------------- sidebar filters
st.sidebar.header("Filters")
threshold = st.sidebar.slider(
    "Risk threshold", min_value=0.0, max_value=0.99, value=float(metrics.threshold), step=0.01,
    help="A transaction is flagged as fraud when its score is at or above this value. "
         "Higher = fewer false alarms, but more fraud is missed. "
         "Starts at the threshold with the best F1 score.")

alerts = alerts_all.copy()
if not alerts.empty:
    alerts["ts"] = pd.to_datetime(alerts.ts)
    alerts["year"] = alerts.ts.dt.year
    alerts["label"] = alerts.is_fraud.map({1: "Fraud", 0: "Not fraud"})
    alerts = year_filter(alerts, key="fraud_years")
    channels = [c for c in CHANNEL_ORDER if c in set(alerts.channel)]
    chosen_channels = st.sidebar.multiselect("Channel", channels, default=channels)
    min_amount = st.sidebar.number_input("Minimum amount (USD)", min_value=0, value=0, step=50)
    only_fraud = st.sidebar.toggle("Confirmed fraud only", value=False)

# ---------------------------------------------------------------- 1. KPI cards
st.subheader("Model performance")
if thresholds.empty:
    # Without the threshold table we only know the numbers at the trained threshold
    row = metrics
    st.caption(f"At the fixed threshold {metrics.threshold:.2f}. "
               "Run 04_fraud_model.py to make the cards follow the slider.")
else:
    row = at_threshold(thresholds, threshold)
    st.caption(f"Precision and recall at threshold {threshold:.2f}, on the whole test set.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("ROC-AUC", f"{metrics.auc:.3f}",
          help="How well the model ranks fraud above normal transactions. 0.5 = random, 1.0 = perfect.")
c2.metric("PR-AUC", f"{metrics.pr_auc:.3f}",
          help="Like ROC-AUC, but stricter when fraud is very rare. The most honest single number here.")
c3.metric("Precision", f"{row.precision:.1%}",
          help="Of all transactions flagged as fraud, the share that really is fraud.")
c4.metric("Recall", f"{row.recall:.1%}",
          help="Of all real fraud, the share the model catches.")

c5, c6, c7, c8 = st.columns(4)
c5.metric("Fraud caught", f"{int(row.tp):,}")
c6.metric("False alarms", f"{int(row.fp):,}")
c7.metric("Fraud missed", f"{int(row.fn):,}")
row_f1 = float(f1_of(row.precision, row.recall))
c8.metric("F1 score", f"{row_f1:.3f}",
          help="One number for the balance between precision and recall: "
               "2 × precision × recall / (precision + recall). "
               "It is high only when both are high. The slider starts at the threshold "
               "with the best F1 score, chosen on the 2017 validation data.")

# ---------------------------------------------------------------- 2 + 3. charts
left, right = st.columns(2)

with left:
    st.markdown("**Precision, recall and F1 score by threshold**")
    if thresholds.empty:
        st.info("No threshold table yet (collection `fraud_thresholds`).")
    else:
        fig = go.Figure()
        fig.add_scatter(x=thresholds.threshold, y=thresholds.precision, name="Precision",
                        mode="lines", line=dict(color=BLUE, width=2),
                        hovertemplate="%{y:.1%}<extra>Precision</extra>")
        fig.add_scatter(x=thresholds.threshold, y=thresholds.recall, name="Recall",
                        mode="lines", line=dict(color=ORANGE, width=2),
                        hovertemplate="%{y:.1%}<extra>Recall</extra>")
        fig.add_scatter(x=thresholds.threshold, y=thresholds.f1, name="F1 score",
                        mode="lines", line=dict(color="#555555", width=2, dash="dash"),
                        hovertemplate="%{y:.1%}<extra>F1 score</extra>")
        # Grey dotted line: the threshold chosen with the slider
        fig.add_vline(x=threshold, line=dict(color="gray", width=1, dash="dot"),
                      annotation_text=f"{threshold:.2f}", annotation_position="top")
        fig.update_layout(hovermode="x unified")
        fig.update_xaxes(title="Threshold", range=[0, 1])
        fig.update_yaxes(title=None, tickformat=".0%", range=[0, 1.02])
        st.plotly_chart(style(fig), use_container_width=True)
        st.caption("Moving the threshold up raises precision (fewer false alarms) "
                   "and lowers recall (more fraud missed). F1 is highest where the two balance.")

with right:
    st.markdown("**Score distribution of high-risk transactions**")
    if alerts.empty:
        st.info("No high-risk transactions yet (collection `fraud_alerts`).")
    else:
        fig = px.histogram(alerts, x="score", color="label", nbins=40, barmode="stack",
                           category_orders={"label": ["Not fraud", "Fraud"]},
                           color_discrete_map=LABEL_COLORS)
        fig.update_traces(hovertemplate="Score %{x}: %{y:,} transactions<extra>%{fullData.name}</extra>",
                          marker_line=dict(width=1, color="white"))   # thin gap between segments
        fig.add_vline(x=threshold, line=dict(color="gray", width=1, dash="dot"))
        fig.update_xaxes(title="Risk score")
        fig.update_yaxes(title=None)
        st.plotly_chart(style(fig), use_container_width=True)
        st.caption(f"Only the {len(alerts_all):,} test transactions with the highest scores "
                   "are stored, not the whole test set.")

# ---------------------------------------------------------------- 4. model comparison
if not models.empty:
    st.subheader("Model comparison")
    # Each model is shown at its own best-F1 threshold (set in 04_fraud_model.py),
    # so the threshold is a column in the table instead of one number here.
    st.caption("Both models are trained on the same data and tested on the same test set. "
               "Each model is shown at the threshold with its best F1 score on the 2017 "
               "validation data. The first row is the best PR-AUC.")
    st.dataframe(
        models.sort_values("pr_auc", ascending=False)[
            ["model", "auc", "pr_auc", "threshold", "precision", "recall", "f1", "tp", "fp", "fn"]],
        hide_index=True, use_container_width=True,
        column_config={
            "model": "Model",
            "f1": st.column_config.NumberColumn("F1 score", format="%.3f"),
            "auc": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
            "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
            "threshold": st.column_config.NumberColumn("Threshold", format="%.2f"),
            "precision": st.column_config.NumberColumn("Precision", format="%.3f"),
            "recall": st.column_config.NumberColumn("Recall", format="%.3f"),
            "tp": st.column_config.NumberColumn("Fraud caught", format="%d"),
            "fp": st.column_config.NumberColumn("False alarms", format="%d"),
            "fn": st.column_config.NumberColumn("Fraud missed", format="%d"),
        })

# ---------------------------------------------------------------- 4a. rare fraud, in plain words
with st.expander("How the model handles rare fraud (class imbalance)"):
    st.markdown(
        "**The problem:** fraud is very rare, about 1 in 1,000 transactions. A model that says "
        "\"no fraud\" every time would be right 99.9 % of the time and still useless.\n\n"
        "**What we do:**\n"
        "- **Sampling in training:** we keep every fraud and only some normal transactions. "
        "This makes training much faster and helps the model see enough fraud.\n"
        "- **Weights:** every fraud counts more than a normal transaction, so the two groups "
        "count equally.\n"
        "- **An honest test:** the test set is never sampled. It has the real, rare fraud, "
        "so the numbers on this page show what would happen in real use.\n"
        "- **The right numbers:** we look at PR-AUC, precision, recall and F1, not accuracy. "
        "Accuracy would look great even for a useless model.\n\n"
        "**A side effect:** sampling and weights push all scores up, so the best threshold is "
        "high (close to 1) and not 0.5.")

# ---------------------------------------------------------------- 4b. effect of the sampling ratio
# Only shown when the experiment has been run (see the top of jobs/04_fraud_model.py).
experiment = load("fraud_ratio_experiment", warn=False)
if not experiment.empty:
    with st.expander("Effect of the sampling ratio (non-fraud rows per fraud row in training)"):
        experiment = (experiment.drop_duplicates("neg_per_fraud", keep="last")
                      .sort_values("neg_per_fraud").reset_index(drop=True))
        st.caption("Training keeps all frauds and only some non-frauds. Here the ratio is changed, "
                   "while the test set stays the same (all transactions from 2018 and later). "
                   "A very large ratio means all non-frauds are used.")
        st.dataframe(
            experiment[["neg_per_fraud", "train_rows", "auc", "pr_auc", "threshold",
                        "precision", "recall", "tp", "fp", "fn"]],
            hide_index=True, use_container_width=True,
            column_config={
                "neg_per_fraud": st.column_config.NumberColumn("Non-fraud per fraud", format="%d"),
                "train_rows": st.column_config.NumberColumn("Training rows", format="%d"),
                "auc": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
                "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
                "threshold": st.column_config.NumberColumn("Threshold", format="%.2f"),
                "precision": st.column_config.NumberColumn("Precision", format="%.3f"),
                "recall": st.column_config.NumberColumn("Recall", format="%.3f"),
                "tp": st.column_config.NumberColumn("Fraud caught", format="%d"),
                "fp": st.column_config.NumberColumn("False alarms", format="%d"),
                "fn": st.column_config.NumberColumn("Fraud missed", format="%d"),
            })

# ---------------------------------------------------------------- 5. high-risk table
st.subheader("High-risk transactions")
flagged = pd.DataFrame()   # stays empty when there are no alerts (used by the AI analyst below)
if not alerts.empty:
    flagged = alerts[(alerts.score >= threshold)
                     & alerts.channel.isin(chosen_channels)
                     & (alerts.amount.abs() >= min_amount)]
    if only_fraud:
        flagged = flagged[flagged.is_fraud == 1]
    flagged = flagged.sort_values("score", ascending=False)

if flagged.empty:
    if not alerts.empty:
        st.info("No transactions match the filters. Lower the threshold or widen the filters.")
else:
    n_real = int(flagged.is_fraud.sum())
    k1, k2, k3 = st.columns(3)
    k1.metric("Flagged transactions", f"{len(flagged):,}")
    k2.metric("Confirmed fraud among them", f"{n_real:,} ({n_real / len(flagged):.1%})")
    k3.metric("Amount at risk (USD)", f"${flagged.amount.abs().sum():,.0f}")

    table = flagged[["ts", "user_id", "card_id", "amount", "channel", "mcc", "state", "score", "label"]]
    st.dataframe(
        table, hide_index=True, use_container_width=True, height=420,
        column_config={
            "ts": st.column_config.DatetimeColumn("Time", format="YYYY-MM-DD HH:mm"),
            "user_id": "User",
            "card_id": "Card",
            "amount": st.column_config.NumberColumn("Amount (USD)", format="$%.2f"),
            "channel": "Channel",
            "mcc": "MCC",
            "state": "State",
            # Bar from 0 to 1 so high scores stand out without reading the number
            "score": st.column_config.ProgressColumn("Risk score", format="%.3f",
                                                     min_value=0.0, max_value=1.0),
            "label": "Actual",
        })
    st.download_button("Download CSV", table.to_csv(index=False),
                       file_name=f"fraud_alerts_threshold_{threshold:.2f}.csv", mime="text/csv")

# ---------------------------------------------------------------- AI analyst
# Everything the page shows, with the current filters, for the AI analyst box at the top.
# Only totals are sent, never single transactions (user_id, card_id).
# Warnings are calculated here, so the language model does not have to judge the numbers itself.
n_fraud_test = int(row.tp + row.fn)   # all fraud in the test set (caught + missed)
quality = []
if n_fraud_test < 30:
    quality.append(f"The test set has only {n_fraud_test} fraud cases. Precision, recall and "
                   "AUC are very uncertain; one more or one fewer catch changes them a lot. "
                   "This looks like a run on sample data, not the full dataset.")
if metrics.auc < 0.6:
    quality.append(f"The main model (GBT) has ROC-AUC {metrics.auc:.3f}. 0.5 is random guessing, "
                   "so this model is close to useless for ranking fraud.")
if row.precision < 0.01 and (row.tp + row.fp) > 0:
    quality.append(f"Precision is {row.precision:.1%}: fewer than 1 in 100 alerts is real fraud, "
                   "so almost all analyst time would go to false alarms.")

ai_context = {
    "page_description": "Fraud model quality (gradient-boosted trees, GBT) on a time-based test "
                        "set (2018 and later), the risk threshold, and the high-risk transactions. "
                        "A transaction is flagged when its score is at or above the threshold.",
    "filters": {"risk_threshold": threshold,
                "years": sorted(alerts.year.unique()) if not alerts.empty else None,
                "channels": chosen_channels if not alerts.empty else None,
                "minimum_amount_usd": min_amount if not alerts.empty else None,
                "confirmed_fraud_only": only_fraud if not alerts.empty else None},
    "main_model_GBT": {"roc_auc": metrics.auc, "pr_auc": metrics.pr_auc,
                       "best_f1_threshold": metrics.threshold},
    "at_selected_threshold": {"threshold": float(row.threshold) if "threshold" in row else threshold,
                              "precision": row.precision, "recall": row.recall,
                              "fraud_caught": int(row.tp), "false_alarms": int(row.fp),
                              "fraud_missed": int(row.fn)},
    "fraud_cases_in_test_set": n_fraud_test,
    "data_quality": quality,
}
if not thresholds.empty:
    # Precision and recall at every 0.1, so the model can talk about the trade-off
    steps = thresholds[(thresholds.threshold * 100).round().astype(int) % 10 == 0]
    ai_context["threshold_curve"] = assistant.records(
        steps, ["threshold", "precision", "recall", "tp", "fp", "fn"])
if not models.empty:
    ranked = models.sort_values("pr_auc", ascending=False)
    ai_context["model_comparison_each_at_own_best_f1_threshold"] = assistant.records(
        ranked, ["model", "auc", "pr_auc", "threshold", "precision", "recall", "f1", "tp", "fp", "fn"])
    best_model = ranked.iloc[0].model
    ai_context["best_model_by_pr_auc"] = best_model
    if "gbt" not in str(best_model).lower() and "gradient" not in str(best_model).lower():
        quality.append(f"{best_model} beats GBT on PR-AUC, but the KPI cards at the top show GBT.")
if not experiment.empty:
    ai_context["sampling_ratio_experiment"] = assistant.records(
        experiment, ["neg_per_fraud", "auc", "pr_auc", "precision", "recall", "tp", "fp", "fn"])
if not alerts.empty:
    ai_context["stored_high_risk_transactions"] = {
        "note": f"Only the {len(alerts_all):,} test transactions with the highest scores are stored.",
        "count_after_year_filter": len(alerts),
        "confirmed_fraud": int(alerts.is_fraud.sum()),
        "median_score_fraud": alerts[alerts.is_fraud == 1].score.median(),
        "median_score_not_fraud": alerts[alerts.is_fraud == 0].score.median(),
    }
if not flagged.empty:
    by_channel = flagged.groupby("channel").agg(flagged=("score", "size"), fraud=("is_fraud", "sum"),
                                                amount_usd=("amount", lambda a: a.abs().sum()))
    by_mcc = flagged.groupby("mcc").agg(flagged=("score", "size"), fraud=("is_fraud", "sum"))
    ai_context["high_risk_table_as_shown"] = {
        "flagged_transactions": len(flagged),
        "confirmed_fraud": int(flagged.is_fraud.sum()),
        "confirmed_share": f"{flagged.is_fraud.mean():.1%}",
        "amount_at_risk_usd": f"${flagged.amount.abs().sum():,.0f}",
        "by_channel": assistant.records(by_channel.reset_index()),
        "top_merchant_categories": assistant.records(
            by_mcc.sort_values("flagged", ascending=False).head(5).reset_index()),
    }

assistant.render("fraud", ai_context, ai_slot)
