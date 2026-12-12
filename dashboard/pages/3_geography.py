"""Page: Geography – owner: Minh (Task 1)
Where the card transactions happen (US states, online, abroad) and in which
merchant categories.
Reads from MongoDB collections (made by jobs/02_descriptive.py, see docs/TASKS.md):
  geo_state, geo_mcc

Layout of the page (top to bottom):
  1. Key numbers          – top state, in-store / online / abroad shares
  2. US map + top states  – the chosen measure per state
  3. Merchant categories  – top categories by the chosen measure
  4. Outside the US       – top countries
  5. State table          – with CSV download

Interactive features: year filter, measure selector, "top N" slider,
minimum transactions (for the fraud rate), CSV download.
"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from db import load, year_filter
import assistant   # AI analyst box (dashboard/assistant.py)

st.set_page_config(page_title="Bank BI – Geography", page_icon=":bank:", layout="wide")

# ---------------------------------------------------------------- settings
# Same colours as on the other pages: blue = volume, orange = fraud
BLUE, ORANGE = "#2a78d6", "#eb6834"

# The 50 US states + DC. Any other value in `state` (except ONLINE and Unknown)
# is a country name: the merchant is outside the US.
US_STATES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN", "IA",
    "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT",
    "VA", "WA", "WV", "WI", "WY", "DC",
}

# Names for common merchant category codes (MCC). Codes that are not in this
# list are shown as "MCC 1234".
MCC_NAMES = {
    "4121": "Taxis and limousines", "4511": "Airlines", "4722": "Travel agencies",
    "4784": "Tolls and bridge fees", "4814": "Telecom services", "4829": "Money transfer",
    "4900": "Utilities", "5211": "Building materials", "5300": "Wholesale clubs",
    "5310": "Discount stores", "5311": "Department stores", "5411": "Grocery stores",
    "5499": "Convenience and food stores", "5541": "Service stations (fuel)",
    "5651": "Clothing stores", "5732": "Electronics stores", "5812": "Restaurants",
    "5813": "Bars", "5814": "Fast food", "5912": "Drug stores and pharmacies",
    "5921": "Liquor stores", "5942": "Book stores", "7011": "Hotels and lodging",
    "7230": "Beauty and barber shops", "7538": "Car repair shops", "7832": "Cinemas",
    "7996": "Amusement parks", "8011": "Doctors", "8021": "Dentists",
}

# Label shown in the selector -> (column, number format in charts, colour)
MEASURES = {
    "Transactions": ("n_transactions", ",.0f", BLUE),
    "Total amount (USD)": ("total_amount", "$,.0f", BLUE),
    "Fraud cases": ("n_fraud", ",.0f", ORANGE),
    "Fraud rate": ("fraud_rate", ".3%", ORANGE),
}


# ---------------------------------------------------------------- helpers
def style(fig: go.Figure, height: int = 380) -> go.Figure:
    """Common look for all charts on the page (same as the other pages)."""
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        barcornerradius=4,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridwidth=0.5)
    return fig


def place_type(state: str) -> str:
    """US state, online purchase, or a merchant outside the US."""
    if state == "ONLINE":
        return "Online"
    if state in US_STATES:
        return "US in-store"
    if state == "Unknown":
        return "Unknown"
    return "Abroad"


def totals(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Add up the chosen years per state (or per category) and compute the fraud rate."""
    out = df.groupby(key, as_index=False)[["n_transactions", "total_amount", "n_fraud"]].sum()
    out["fraud_rate"] = out.n_fraud / out.n_transactions
    return out


def top_bar(df: pd.DataFrame, label_col: str, top_n: int) -> go.Figure:
    """Horizontal bar chart of the top N rows by the chosen measure."""
    top = df.nlargest(top_n, column).sort_values(column)   # largest bar on top
    fig = px.bar(top, x=column, y=label_col, orientation="h",
                 custom_data=["n_transactions", "n_fraud"])
    fig.update_traces(
        marker_color=color,
        hovertemplate=("<b>%{y}</b><br>" + measure + f": %{{x:{number_format}}}<br>"
                       "Transactions: %{customdata[0]:,}<br>"
                       "Fraud cases: %{customdata[1]:,}<extra></extra>"))
    fig.update_xaxes(title=None, tickformat=number_format)
    fig.update_yaxes(title=None, type="category")
    return style(fig, height=max(260, 26 * len(top) + 60))


# ---------------------------------------------------------------- data
st.title("Geography")
st.caption("Where and how are our cards used? See the states, online and foreign use, "
           "and the types of shops where the money is spent. Refunds are left out. "
           "For: regional managers, partnerships and card product teams.")
ai_slot = assistant.slot()   # filled at the end of the page, when all numbers are known

# Stop if job 02 has not run yet (load() shows a warning)
states_all = load("geo_state")
if states_all.empty:
    st.stop()
mcc_all = load("geo_mcc")

# ---------------------------------------------------------------- sidebar filters
st.sidebar.header("Filters")
states_years = year_filter(states_all, key="geo_years")
chosen_years = sorted(states_years.year.unique())
measure = st.sidebar.selectbox("Measure", list(MEASURES),
                               help="The number shown on the map and in the bar charts.")
column, number_format, color = MEASURES[measure]
top_n = st.sidebar.slider("Show top", min_value=5, max_value=25, value=10, step=5)
min_tx = st.sidebar.number_input(
    "Minimum transactions (fraud rate only)", min_value=0, value=1000, step=500,
    help="A place with very few transactions can get an extreme fraud rate by chance. "
         "Places below this number are hidden when the measure is Fraud rate.")

states = totals(states_years, "state")
states["type"] = states.state.map(place_type)


def enough_volume(df: pd.DataFrame) -> pd.DataFrame:
    """For the fraud rate, hide rows with too few transactions to be reliable."""
    return df[df.n_transactions >= min_tx] if column == "fraud_rate" else df


# ---------------------------------------------------------------- 1. key numbers
us = states[states.type == "US in-store"]
n_total = states.n_transactions.sum()
share = states.groupby("type").n_transactions.sum() / n_total   # share per place type

c1, c2, c3, c4 = st.columns(4)
if not us.empty:
    top_state = us.loc[us.n_transactions.idxmax()]
    c1.metric("Top state", top_state.state,
              f"{top_state.n_transactions / n_total:.1%} of transactions", delta_color="off")
c2.metric("US in-store", f"{share.get('US in-store', 0):.1%}",
          help="Share of transactions made in a shop in the US.")
c3.metric("Online", f"{share.get('Online', 0):.1%}",
          help="Share of transactions made online (no state).")
c4.metric("Abroad", f"{share.get('Abroad', 0):.2%}",
          help="Share of transactions at merchants outside the US.")
st.caption("Years: " + ", ".join(str(y) for y in chosen_years))
st.markdown(
    f"**In short:** {share.get('US in-store', 0):.0%} of card payments are made in shops in the US, "
    f"{share.get('Online', 0):.0%} online and {share.get('Abroad', 0):.1%} abroad. "
    + (f"{top_state.state} is the biggest state with {top_state.n_transactions / n_total:.1%} "
       "of all transactions." if not us.empty else ""))

# ---------------------------------------------------------------- 2. map + top states
st.subheader("US states")
left, right = st.columns([3, 2])
us_shown = enough_volume(us)

with left:
    st.markdown(f"**{measure} by state**")
    if us_shown.empty:
        st.info("No US states to show. Lower the minimum number of transactions.")
    else:
        fig = go.Figure(go.Choropleth(
            locations=us_shown.state, z=us_shown[column], locationmode="USA-states",
            # Light to dark in one colour: darker = more
            colorscale=[[0, "#eef4fc"], [1, color]],
            marker_line_color="white", marker_line_width=0.5,
            customdata=us_shown[["n_transactions", "n_fraud"]],
            colorbar=dict(title=None, tickformat=number_format, thickness=12, len=0.7),
            hovertemplate=("<b>%{location}</b><br>" + measure + f": %{{z:{number_format}}}<br>"
                           "Transactions: %{customdata[0]:,}<br>"
                           "Fraud cases: %{customdata[1]:,}<extra></extra>")))
        fig.update_geos(scope="usa", bgcolor="rgba(0,0,0,0)", lakecolor="rgba(0,0,0,0)")
        st.plotly_chart(style(fig), use_container_width=True)

with right:
    st.markdown(f"**Top {top_n} states**")
    if not us_shown.empty:
        st.plotly_chart(top_bar(us_shown, "state", top_n), use_container_width=True)

# ---------------------------------------------------------------- 3. merchant categories
st.subheader("Merchant categories")
if mcc_all.empty:
    st.info("No merchant category data yet (collection `geo_mcc`).")
else:
    mcc = totals(mcc_all[mcc_all.year.isin(chosen_years)], "mcc")
    mcc["mcc"] = mcc.mcc.astype(str)
    # "Grocery stores (5411)", or "MCC 1234" when the code is not in MCC_NAMES
    mcc["category"] = mcc.mcc.map(lambda c: f"{MCC_NAMES[c]} ({c})" if c in MCC_NAMES else f"MCC {c}")
    mcc["avg_amount"] = mcc.total_amount / mcc.n_transactions
    mcc_shown = enough_volume(mcc)

    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"**Top {top_n} categories by {measure.lower()}**")
        if mcc_shown.empty:
            st.info("No categories to show. Lower the minimum number of transactions.")
        else:
            st.plotly_chart(top_bar(mcc_shown, "category", top_n), use_container_width=True)
    with right:
        st.markdown("**All categories**")
        st.dataframe(
            mcc.sort_values(column, ascending=False)[
                ["category", "n_transactions", "total_amount", "avg_amount", "n_fraud", "fraud_rate"]]
            .assign(fraud_rate=lambda d: d.fraud_rate * 100),   # shown as a percent
            hide_index=True, use_container_width=True, height=max(260, 26 * top_n + 60),
            column_config={
                "category": "Category",
                "n_transactions": st.column_config.NumberColumn("Transactions", format="%d"),
                "total_amount": st.column_config.NumberColumn("Total (USD)", format="$%.0f"),
                "avg_amount": st.column_config.NumberColumn("Average (USD)", format="$%.2f"),
                "n_fraud": st.column_config.NumberColumn("Fraud cases", format="%d"),
                "fraud_rate": st.column_config.NumberColumn("Fraud rate", format="%.3f%%"),
            })

# ---------------------------------------------------------------- 4. outside the US
abroad = enough_volume(states[states.type == "Abroad"])
if not abroad.empty:
    st.subheader("Outside the US")
    st.markdown(f"**Top {top_n} countries by {measure.lower()}**")
    st.plotly_chart(top_bar(abroad, "state", top_n), use_container_width=True)
    st.caption("Merchants outside the US have the country name in the `state` column.")

# ---------------------------------------------------------------- 5. state table
st.subheader("All places")
table = states.sort_values(column, ascending=False)[
    ["state", "type", "n_transactions", "total_amount", "n_fraud", "fraud_rate"]]
table_view = table.assign(fraud_rate=table.fraud_rate * 100)   # shown as a percent
st.dataframe(
    table_view, hide_index=True, use_container_width=True, height=380,
    column_config={
        "state": "State / country",
        "type": "Type",
        "n_transactions": st.column_config.NumberColumn("Transactions", format="%d"),
        "total_amount": st.column_config.NumberColumn("Total (USD)", format="$%.0f"),
        "n_fraud": st.column_config.NumberColumn("Fraud cases", format="%d"),
        "fraud_rate": st.column_config.NumberColumn("Fraud rate", format="%.3f%%"),
    })
st.download_button("Download CSV", table.to_csv(index=False),
                   file_name="geography_by_state.csv", mime="text/csv")
# ---------------------------------------------------------------- AI analyst
# Everything the page shows, with the current filters, for the AI analyst box at the top.
# Warnings are calculated here, so the language model does not have to judge the numbers itself.
place_columns = ["state", "type", "n_transactions", "total_amount", "n_fraud", "fraud_rate"]
n_fraud_total = int(states.n_fraud.sum())
quality = []
if n_fraud_total < 100:
    quality.append(f"Only {n_fraud_total} fraud cases in total. Fraud counts and rates per state "
                   "or category are too small to compare; differences are mostly chance.")
if n_total < 1_000_000:
    quality.append(f"Only {n_total:,.0f} transactions. The full dataset has about 24 million, "
                   "so this is probably sample or demo data.")
if not us.empty and us.n_transactions.max() < 1.2 * us.nlargest(min(10, len(us)), "n_transactions").n_transactions.min():
    quality.append("The top US states have almost the same number of transactions (less than 20 % "
                   "apart), so their ranking says little.")
if share.get("Abroad", 0) == 0:
    quality.append("There are no transactions abroad in the selected data.")

ai_context = {
    "page_description": "Where the cards are used (US states in-store, online, abroad) and in "
                        "which merchant categories. Refunds are left out.",
    "filters": {"years": chosen_years, "measure": measure, "show_top": top_n,
                "minimum_transactions_for_fraud_rate": min_tx},
    "key_numbers_as_shown": {
        "top_state": [top_state.state, f"{top_state.n_transactions / n_total:.1%} of transactions"]
                     if not us.empty else None,
        "US in-store": f"{share.get('US in-store', 0):.1%}",
        "Online": f"{share.get('Online', 0):.1%}",
        "Abroad": f"{share.get('Abroad', 0):.2%}",
    },
    "transactions_total": n_total,
    "fraud_cases_total": n_fraud_total,
    "fraud_by_place_type": assistant.records(
        totals(states, "type"), ["type", "n_transactions", "n_fraud", "fraud_rate"]),
    f"top_{top_n}_us_states_by_{column}": assistant.records(
        us_shown.nlargest(top_n, column), place_columns),
    "data_quality": quality,
}
if not abroad.empty:
    ai_context[f"top_{top_n}_countries_by_{column}"] = assistant.records(
        abroad.nlargest(top_n, column), place_columns)
if not mcc_all.empty:
    ai_context[f"top_{top_n}_merchant_categories_by_{column}"] = assistant.records(
        mcc_shown.nlargest(top_n, column),
        ["category", "n_transactions", "total_amount", "avg_amount", "n_fraud", "fraud_rate"])
    spread = mcc.n_transactions.max() / max(mcc.n_transactions.min(), 1)
    if spread < 1.2:
        quality.append("All merchant categories have almost the same number of transactions "
                       "(less than 20 % apart). That is unusual for real card data and suggests "
                       "generated test data; the category ranking says little.")

assistant.render("geography", ai_context, ai_slot)
