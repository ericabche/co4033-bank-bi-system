"""Page: Overview – owner: Erica (Task 0)
KPI cards, monthly trends and channel mix for the selected years.
Reads from MongoDB collections: kpi_monthly, kpi_channel (see docs/TASKS.md)

Layout of the page (top to bottom):
  1. Key figures   – four KPI cards, compared with the period before
  2. Monthly trend – line chart with a measure selector and a 3-month average
  3. Payment channels – share of transactions and fraud rate per channel
  4. Monthly figures – table with CSV download
"""
import pandas as pd
import plotly.express as px          # quick charts from a DataFrame
import plotly.graph_objects as go    # charts built step by step
import streamlit as st

# Shared helpers for all pages (dashboard/db.py):
#   load(collection)      -> MongoDB collection as a pandas DataFrame
#   year_filter(df, key)  -> adds a year selector to the sidebar and filters df
from db import load, year_filter
import assistant   # AI analyst box (dashboard/assistant.py)

# Browser tab title and icon. "wide" uses the full width of the screen.
st.set_page_config(page_title="Bank BI – Overview", page_icon=":bank:", layout="wide")

# ---------------------------------------------------------------- settings
# Each channel always has the same colour on every chart, so Chip is blue
# everywhere even if a filter removes one of the other channels.
# The three colours are tested to be easy to tell apart, also for colour-blind readers.
CHANNEL_COLORS = {"Chip": "#2a78d6", "Swipe": "#eb6834", "Online": "#1baf7a"}
CHANNEL_ORDER = ["Chip", "Swipe", "Online"]   # fixed order in legends and bars
LINE_COLOR = "#2a78d6"                        # colour of the monthly trend line

# Measures the user can pick for the trend chart.
#   label shown in the app: (column in kpi_monthly, how to combine, display format)
# The format string is used in the "Highest month" sentence under the chart.
METRICS = {
    "Total volume (USD)": ("total_amount", "sum", "${:,.0f}"),
    "Transactions": ("n_transactions", "sum", "{:,.0f}"),
    "Active users": ("active_users", "mean", "{:,.0f}"),
    "Average amount (USD)": ("avg_amount", "mean", "${:,.2f}"),
    "Fraud rate": ("fraud_rate", "mean", "{:.3%}"),
}


# ---------------------------------------------------------------- helpers
def year_summary(df: pd.DataFrame) -> dict:
    """KPIs for a set of months.

    Average amount and fraud rate are calculated from the totals
    (total amount / transactions), not as the mean of the monthly values.
    That way a busy month counts more than a quiet month.
    The "if n else 0" parts avoid dividing by zero when df is empty.
    """
    n = df.n_transactions.sum()
    return {
        "n": n,
        "amount": df.total_amount.sum(),
        "avg": df.total_amount.sum() / n if n else 0,
        "fraud_rate": df.n_fraud.sum() / n if n else 0,
    }


def pct_change(new: float, old: float) -> str | None:
    """Change in percent as text, e.g. "+8.0%". None if there is nothing to compare with."""
    return f"{(new - old) / old:+.1%}" if old else None


def style(fig: go.Figure, height: int = 340) -> go.Figure:
    """Common look for all charts on the page: same height, small margins,
    legend above the chart, no axis titles and light grid lines."""
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        hovermode="x unified",   # one tooltip for all lines at the same date
        barcornerradius=4,       # slightly rounded bars
    )
    fig.update_xaxes(showgrid=False, title=None)
    fig.update_yaxes(title=None, gridwidth=0.5)
    return fig


# ---------------------------------------------------------------- header
st.title("Overview")
st.caption("How is card use developing, and where is the fraud risk? "
           "Use this page to see the size of the business, the busy months and the safest payment channels. "
           "For: managers.")
ai_slot = assistant.slot()   # filled at the end of the page, when all numbers are known
takeaway_slot = st.container()   # plain-language summary, filled at the end of the page

# One row per year and month, made by jobs/02_descriptive.py.
# If the collection is empty, load() shows a warning and we stop the page here.
monthly_all = load("kpi_monthly")
if monthly_all.empty:
    st.stop()

monthly_all = monthly_all.sort_values(["year", "month"])
# Year selector in the sidebar. monthly = only the selected years,
# monthly_all = every year (needed to find the period before).
monthly = year_filter(monthly_all, key="overview_years")
years = sorted(monthly.year.unique())

st.sidebar.caption(f"Showing {years[0]}–{years[-1]}" if len(years) > 1 else f"Showing {years[0]}")

# ---------------------------------------------------------------- KPI cards
# Compare the selected period with the same number of MONTHS just before it.
# Example: 2018-2020 in this data is 26 months (2020 has only Jan-Feb), so it is
# compared with the 26 months before Jan 2018. Comparing with 36 full months
# would make the change look much too negative.
first, last = years[0], years[-1]
ordered = monthly_all.reset_index(drop=True)
sel_idx = ordered.index[ordered.year.isin(years)]
n_months = len(sel_idx)
prev_rows = ordered.iloc[max(sel_idx[0] - n_months, 0):sel_idx[0]]
selected = year_summary(monthly)
# Only compare if there are enough earlier months, otherwise the change is misleading.
previous = year_summary(prev_rows) if len(prev_rows) == n_months else None


def delta(key: str) -> str | None:
    """Change for one KPI, shown as the small green/red arrow under the number."""
    return pct_change(selected[key], previous[key]) if previous else None


period = f"{first}–{last}" if first != last else str(first)
if previous:
    pf, pl = prev_rows.iloc[0], prev_rows.iloc[-1]
    prev_period = f"{int(pf.year)}-{int(pf.month):02d} to {int(pl.year)}-{int(pl.month):02d}"
st.subheader("Key figures")
st.caption(f"Totals for {period}." +
           (f" Change is compared with the {n_months} months before ({prev_period})." if previous else
            " No earlier period to compare with."))

# Four cards side by side
c1, c2, c3, c4 = st.columns(4)
c1.metric("Transactions", f"{selected['n']:,.0f}", delta("n"))
c2.metric("Total volume (USD)", f"${selected['amount']:,.0f}", delta("amount"))
c3.metric("Average amount (USD)", f"${selected['avg']:,.2f}", delta("avg"))
# delta_color="inverse": for fraud, going down is good, so a decrease is shown in green
one_in = f"About 1 in {1 / selected['fraud_rate']:,.0f} transactions is fraud. " if selected["fraud_rate"] else ""
c4.metric("Fraud rate", f"{selected['fraud_rate']:.3%}", delta("fraud_rate"),
          delta_color="inverse",
          help=one_in + "Share of transactions labelled as fraud. Lower is better.")

# ---------------------------------------------------------------- trend
st.subheader("Monthly trend")
left, right = st.columns([3, 1])   # measure buttons get 3/4 of the width, the toggle 1/4
metric_label = left.radio("Measure", list(METRICS), horizontal=True, label_visibility="collapsed")
smooth = right.toggle("3-month average", value=False)
column, _, fmt = METRICS[metric_label]   # the "how to combine" value is not needed here

# Plotly needs a real date for the x-axis: the first day of each month
trend = monthly.assign(date=pd.to_datetime(dict(year=monthly.year, month=monthly.month, day=1)))
# Number format in the tooltip: percent, dollars or a plain number
hover_fmt = ":.3%" if column == "fraud_rate" else (":$,.0f" if "amount" in column else ":,.0f")

fig = go.Figure()
# Solid line: the value for each month
fig.add_scatter(x=trend.date, y=trend[column], name=metric_label, mode="lines",
                line=dict(color=LINE_COLOR, width=2),
                hovertemplate=f"%{{y{hover_fmt}}}<extra>{metric_label}</extra>")
if smooth:
    # Dotted line: average of this month and the two before it.
    # This evens out monthly ups and downs so the long-term trend is easier to see.
    fig.add_scatter(x=trend.date, y=trend[column].rolling(3, min_periods=1).mean(),
                    name="3-month average", mode="lines",
                    line=dict(color=LINE_COLOR, width=2, dash="dot"),
                    hovertemplate=f"%{{y{hover_fmt}}}<extra>3-month avg</extra>")
fig.update_layout(showlegend=smooth)   # a legend is only needed when there are two lines
if column == "fraud_rate":
    fig.update_yaxes(tickformat=".2%")
st.plotly_chart(style(fig), use_container_width=True)

# Short text insight under the chart: the month with the highest value
best = trend.loc[trend[column].idxmax()]
st.caption(f"Highest month: **{best.date:%B %Y}** with {fmt.format(best[column])}.")

# ---------------------------------------------------------------- channels
# One row per year and channel (Chip / Swipe / Online), made by jobs/02_descriptive.py
channels_all = load("kpi_channel")
if not channels_all.empty:
    channels = channels_all[channels_all.year.isin(years)]   # same years as the filter
    st.subheader("Payment channels")
    col_a, col_b = st.columns(2)

    # Left chart: each channel's share of all transactions in that year.
    # transform("sum") puts the yearly total on every row, so each share is row / yearly total.
    share = channels.assign(
        share=channels.n_transactions / channels.groupby("year").n_transactions.transform("sum"))
    fig_share = px.bar(
        share, x="share", y=share.year.astype(str), color="channel", orientation="h",
        category_orders={"channel": CHANNEL_ORDER}, color_discrete_map=CHANNEL_COLORS,
        custom_data=["channel", "n_transactions"])   # extra values for the tooltip
    fig_share.update_traces(
        hovertemplate="%{customdata[0]}: %{x:.1%} (%{customdata[1]:,} tx)<extra></extra>")
    fig_share.update_layout(barmode="stack", hovermode="closest", bargap=0.35)
    fig_share.update_xaxes(tickformat=".0%", range=[0, 1])
    # type="category": show years as labels (2017, 2018), not as numbers (2017.5)
    # autorange="reversed": the earliest year at the top
    fig_share.update_yaxes(type="category", autorange="reversed")
    col_a.markdown("**Share of transactions by channel**")
    col_a.plotly_chart(style(fig_share).update_layout(hovermode="closest"),
                       use_container_width=True)

    # Right chart: fraud rate per channel for all selected years together
    fraud = channels.groupby("channel", as_index=False)[["n_fraud", "n_transactions"]].sum()
    fraud["fraud_rate"] = fraud.n_fraud / fraud.n_transactions
    fig_fraud = px.bar(
        fraud, x="channel", y="fraud_rate", color="channel", text="fraud_rate",
        category_orders={"channel": CHANNEL_ORDER}, color_discrete_map=CHANNEL_COLORS,
        custom_data=["n_fraud"])
    fig_fraud.update_traces(
        texttemplate="%{text:.2%}", textposition="outside",   # value above each bar
        cliponaxis=False,                                       # so the label is not cut off
        hovertemplate="%{x}: %{y:.3%} (%{customdata[0]:,} frauds)<extra></extra>")
    fig_fraud.update_layout(showlegend=False, bargap=0.45)    # the x-axis already names the channels
    fig_fraud.update_yaxes(tickformat=".2%")
    col_b.markdown("**Fraud rate by channel**")
    col_b.plotly_chart(style(fig_fraud).update_layout(hovermode="closest"),
                       use_container_width=True)

    # Short text insight: compare online payments with chip payments.
    # Only shown when both channels exist and chip has a fraud rate above zero.
    online = fraud.set_index("channel").fraud_rate
    if {"Online", "Chip"} <= set(online.index) and online["Chip"] > 0:
        ratio = online["Online"] / online["Chip"]
        if ratio >= 1:
            st.caption(f"Online payments are **{ratio:.1f}×** as likely to be fraud as chip payments.")
        else:
            st.caption(f"Online payments are **{1 / ratio:.1f}× less** likely to be fraud than chip payments"
                       f" ({online['Online']:.2%} vs {online['Chip']:.2%}).")
        st.caption("What it means: the channel with the highest fraud rate is where the bank "
                   "should look first, for example with extra checks or customer warnings. "
                   "The Fraud page shows which transactions to check.")

# ---------------------------------------------------------------- table + export
# Folded section with the raw monthly numbers, so readers can check the charts
# and download the data for the selected years.
with st.expander("Monthly figures (table)"):
    table = monthly[["year", "month", "n_transactions", "total_amount", "avg_amount",
                     "active_users", "n_fraud", "fraud_rate"]]
    st.dataframe(
        table, hide_index=True, use_container_width=True,
        # Readable column names and number formats (the data itself is not changed)
        column_config={
            "year": st.column_config.NumberColumn("Year", format="%d"),
            "month": st.column_config.NumberColumn("Month", format="%d"),
            "n_transactions": st.column_config.NumberColumn("Transactions", format="%d"),
            "total_amount": st.column_config.NumberColumn("Total (USD)", format="$%.0f"),
            "avg_amount": st.column_config.NumberColumn("Average (USD)", format="$%.2f"),
            "active_users": st.column_config.NumberColumn("Active users", format="%d"),
            "n_fraud": st.column_config.NumberColumn("Frauds", format="%d"),
            "fraud_rate": st.column_config.NumberColumn("Fraud rate", format="%.4f"),
        })
    # File name includes the selected years, e.g. overview_2017-2019.csv
    st.download_button("Download CSV", table.to_csv(index=False),
                       file_name=f"overview_{years[0]}-{years[-1]}.csv", mime="text/csv")
# ---------------------------------------------------------------- AI analyst
# Everything the page shows, with the current filters, for the AI analyst box at the top.
# Changes and warnings are calculated here, so the language model does not have to do maths.
n_fraud_selected = int(monthly.n_fraud.sum())
quality = []
if n_fraud_selected < 100:
    quality.append(f"Only {n_fraud_selected} fraud cases in the selected period: changes in the "
                   "fraud rate can easily be random noise.")
if monthly.n_fraud.median() < 10:
    quality.append("Most months have fewer than 10 fraud cases, so the monthly fraud-rate line "
                   "mostly shows random ups and downs.")
if previous is None:
    quality.append("There is no earlier period of the same length, so no change can be shown.")
if selected["n"] < 1_000_000:
    quality.append(f"Only {selected['n']:,.0f} transactions in the selected period. The full "
                   "dataset has about 24 million (about 2.5 million a year), so this is probably "
                   "sample or demo data. Do not draw business conclusions from it.")

# Average volume per calendar month (1-12), relative to the average month: shows seasonality
by_month = monthly.groupby("month").total_amount.mean()
seasonality = (by_month / by_month.mean() - 1).round(3).to_dict()

ai_context = {
    "page_description": "Monthly KPIs for card transactions. The KPI cards compare the selected "
                        "years with the same number of months just before them.",
    "filters": {"years": years, "trend_measure": metric_label, "three_month_average": smooth},
    "kpi_cards_as_shown": {
        "period": period,
        "compared_with": prev_period if previous else None,
        "Transactions": [f"{selected['n']:,.0f}", delta("n")],
        "Total volume (USD)": [f"${selected['amount']:,.0f}", delta("amount")],
        "Average amount (USD)": [f"${selected['avg']:,.2f}", delta("avg")],
        "Fraud rate": [f"{selected['fraud_rate']:.3%}", delta("fraud_rate")],
    },
    "fraud_cases_selected_period": n_fraud_selected,
    "fraud_cases_previous_period": int(prev_rows.n_fraud.sum()) if previous else None,
    "trend_chart": {"measure": metric_label,
                    "highest_month": f"{best.date:%B %Y}",
                    "highest_value": fmt.format(best[column]),
                    "lowest_month": f"{trend.loc[trend[column].idxmin()].date:%B %Y}",
                    "lowest_value": fmt.format(trend[column].min())},
    "volume_by_calendar_month_vs_average_month": seasonality,
    "monthly": assistant.records(monthly, ["year", "month", "n_transactions", "total_amount",
                                           "avg_amount", "active_users", "n_fraud", "fraud_rate"]),
    "data_quality": quality,
}
if not channels_all.empty:
    ai_context["channel_share_by_year"] = assistant.records(
        share, ["year", "channel", "n_transactions", "share"])
    ai_context["fraud_by_channel"] = assistant.records(
        fraud, ["channel", "n_transactions", "n_fraud", "fraud_rate"])
    if {"Online", "Chip"} <= set(online.index) and online["Chip"] > 0:
        ai_context["online_vs_chip_fraud_rate_ratio"] = round(online["Online"] / online["Chip"], 2)
    if fraud.n_fraud.min() < 30:
        quality.append("At least one channel has fewer than 30 fraud cases, so the fraud rate "
                       "per channel is uncertain.")

# ---------------------------------------------------------------- key takeaways
# A short summary in plain words for readers who do not want to read the charts.
# Calculated from the same numbers as the page (no AI), so it always matches the cards.
def money(value: float) -> str:
    return f"\\${value:,.0f}"   # escaped dollar sign: Streamlit would read $...$ as a formula


points = []
if previous:
    change = selected["n"] / previous["n"] - 1
    trend_word = ("about the same as" if abs(change) < 0.02
                  else f"{abs(change):.1%} {'higher' if change > 0 else 'lower'} than")
    points.append(f"Card use is {trend_word} in the {n_months} months before: "
                  f"{selected['n']:,.0f} transactions, {money(selected['amount'])} in total.")
else:
    points.append(f"{selected['n']:,.0f} transactions, {money(selected['amount'])} in total.")
peak = monthly.loc[monthly.total_amount.idxmax()]
points.append(f"The busiest month is {pd.Timestamp(year=int(peak.year), month=int(peak.month), day=1):%B %Y} "
              f"with {money(peak.total_amount)}.")
points.append(f"{selected['fraud_rate']:.2%} of the transactions are fraud.")
if not channels_all.empty and len(fraud) > 1:
    worst, safest = fraud.loc[fraud.fraud_rate.idxmax()], fraud.loc[fraud.fraud_rate.idxmin()]
    points.append(f"{worst.channel} payments have the highest fraud rate ({worst.fraud_rate:.2%}) "
                  f"and {safest.channel} payments the lowest ({safest.fraud_rate:.2%}).")
with takeaway_slot:
    st.info("**Key takeaways**\n\n" + "\n".join(f"- {point}" for point in points),
            icon=":material/lightbulb:")

assistant.render("overview", ai_context, ai_slot)
