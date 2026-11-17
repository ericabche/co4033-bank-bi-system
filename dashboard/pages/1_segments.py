"""Page: Segments – owner: Long (Task 2)
Customer segments from K-means: size and profile of each segment, how the
customers spread, and why this number of segments was chosen.
Reads from MongoDB collections (made by jobs/03_segmentation.py, see docs/TASKS.md):
  segment_profiles, user_segments, segment_k_scores

Layout of the page (top to bottom):
  1. Key numbers        – customers, number of segments, largest segment, silhouette
  2. Segment profiles   – size of each segment, and how it differs from the average customer
  3. Customers          – scatter plot of two features you choose
  4. Choice of K        – silhouette score for every K that was tested
  5. Customer table     – filtered list with CSV download

Interactive features: segment filter, X and Y feature for the scatter plot,
log scale toggle, minimum number of transactions, CSV download.
"""
import pandas as pd
import math
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from db import load

st.set_page_config(page_title="Bank BI – Segments", page_icon=":bank:", layout="wide")

# ---------------------------------------------------------------- settings
# Same blue and orange as on the other pages, plus four more colours so that
# up to six segments each get their own colour. A segment keeps its colour in
# every chart on the page.
BLUE, ORANGE = "#2a78d6", "#eb6834"
SEGMENT_COLORS = [BLUE, ORANGE, "#1f9e89", "#8a5cd6", "#d4a017", "#6b7280"]

# Feature name in the data -> label shown on the page
FEATURES = {
    "n_tx": "Transactions",
    "avg_amount": "Average amount (USD)",
    "total_amount": "Total amount (USD)",
    "online_share": "Online share",
    "n_categories": "Merchant categories",
    "n_merchants": "Merchants",
    "active_days": "Active days",
}


# ---------------------------------------------------------------- helpers
def style(fig: go.Figure, height: int = 320) -> go.Figure:
    """Common look for all charts on the page (same as the other pages)."""
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        barcornerradius=4,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridwidth=0.5)
    return fig


def segment_name(number: int) -> str:
    """Text label for a segment number. Text makes Plotly use separate colours."""
    return f"Segment {int(number)}"


def log_ticks(values: pd.Series) -> dict:
    """Show powers of ten on positive log axes (from the main branch)."""
    low, high = math.floor(math.log10(values.min())), math.ceil(math.log10(values.max()))
    powers = [10 ** exponent for exponent in range(low, high + 1)]
    return dict(tickmode="array", tickvals=powers, ticktext=[f"{v:,.0f}" for v in powers])


# ---------------------------------------------------------------- data
st.title("Segments")
st.caption("Purchases only, across the full observation period. Segment IDs are ordered "
           "by average total spending per customer, highest first.")

# Stop if the job has not run yet (load() shows a warning)
profiles = load("segment_profiles")
users_all = load("user_segments")
if profiles.empty or users_all.empty:
    st.stop()
k_scores = load("segment_k_scores")    # may be empty with old demo data

# Accept profiles produced by the earlier job, as well as the shared contract.
profiles = profiles.rename(columns={f"mean_{f}": f for f in FEATURES if f not in profiles})
for frame, required in [(profiles, {"segment", "n_users", *FEATURES}),
                        (users_all, {"user_id", "segment", *FEATURES})]:
    missing = required - set(frame.columns)
    if missing:
        st.error("Missing fields: " + ", ".join(sorted(missing)))
        st.stop()
    numeric = list(required - {"user_id"})
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
    if frame[numeric].isna().any().any() or frame[numeric].isin([float("inf"), -float("inf")]).any().any():
        st.error("Segment data contains missing or non-finite numbers. Rerun job 03.")
        st.stop()
if (profiles.n_users <= 0).any():
    st.error("Segment sizes must be positive.")
    st.stop()
if not k_scores.empty and not {"k", "silhouette", "chosen"} <= set(k_scores.columns):
    st.warning("K scores have an older schema; rerun job 03.")
    k_scores = pd.DataFrame()

profiles = profiles.sort_values("segment").reset_index(drop=True)
profiles["name"] = profiles.segment.map(segment_name)
users_all["name"] = users_all.segment.map(segment_name)
names = list(profiles.name)
color_map = {name: SEGMENT_COLORS[i % len(SEGMENT_COLORS)] for i, name in enumerate(names)}

# ---------------------------------------------------------------- sidebar filters
st.sidebar.header("Filters")
chosen = st.sidebar.multiselect("Segments", names, default=names)
max_tx = int(users_all.n_tx.max())
min_tx = st.sidebar.slider("Minimum transactions per customer", 0, max_tx, 0,
                           step=max(1, max_tx // 100),
                           help="Hide customers with very few transactions.")

st.sidebar.header("Scatter plot")
feature_keys = list(FEATURES)
x_col = st.sidebar.selectbox("X axis", feature_keys, index=feature_keys.index("n_tx"),
                             format_func=FEATURES.get)
y_col = st.sidebar.selectbox("Y axis", feature_keys, index=feature_keys.index("avg_amount"),
                             format_func=FEATURES.get)
log_scale = st.sidebar.toggle("Log scale", value=True,
                              help="Spreads out the points when a few customers have very high values.")

# An empty selection intentionally gives an empty customer view.
users = users_all[users_all.name.isin(chosen) & (users_all.n_tx >= min_tx)]
st.caption("KPI cards and profiles describe all customers. Filters apply to the scatter plot and CSV table.")

# ---------------------------------------------------------------- 1. key numbers
largest = profiles.loc[profiles.n_users.idxmax()]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{len(users_all):,}")
c2.metric("Segments (K)", f"{len(profiles)}")
c3.metric("Largest segment", largest["name"],
          f"{largest.n_users / profiles.n_users.sum():.0%} of customers", delta_color="off")
if not k_scores.empty and "chosen" in k_scores:
    selected_scores = k_scores[k_scores.chosen.eq(True)]
    if len(selected_scores) == 1:
        c4.metric("Silhouette score", f"{selected_scores.iloc[0].silhouette:.3f}",
                  help="Squared Euclidean silhouette on scaled features; higher indicates better separation.")
    else:
        st.warning("Expected exactly one chosen K. Rerun job 03.")

# ---------------------------------------------------------------- 2. segment profiles
st.subheader("Segment profiles")
left, right = st.columns([1, 2])

with left:
    st.markdown("**Customers per segment**")
    fig = px.bar(profiles, x="name", y="n_users", color="name", color_discrete_map=color_map,
                 text="n_users")
    fig.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False,
                      hovertemplate="%{x}: %{y:,} customers<extra></extra>")
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title=None)
    fig.update_yaxes(title=None)
    st.plotly_chart(style(fig), use_container_width=True)

with right:
    st.markdown("**How each segment differs from the average customer**")
    # Average of all customers for every feature, then each segment relative to
    # it: +0.50 = 50 % above the average customer, -0.50 = 50 % below.
    overall = users_all[feature_keys].mean()
    relative = profiles.set_index("name")[feature_keys].div(overall.where(overall.ne(0))).sub(1)
    fig = go.Figure(go.Heatmap(
        z=relative.values, x=[FEATURES[f] for f in feature_keys], y=relative.index,
        # Blue = above average, orange = below, white = like the average customer
        colorscale=[[0, ORANGE], [0.5, "#ffffff"], [1, BLUE]], zmid=0, zmin=-1, zmax=1,
        text=relative.values, texttemplate="%{text:+.0%}",
        hovertemplate="%{y}, %{x}: %{text:+.0%} vs. average<extra></extra>",
        showscale=False, xgap=2, ygap=2))
    fig.update_yaxes(autorange="reversed")   # Segment 0 on top
    st.plotly_chart(style(fig), use_container_width=True)
    st.caption("Blue = above the average customer, orange = below. "
               "Blank cells have a zero overall average. Colours saturate at ±100%. "
               "Use the actual profiles to name segments after validating real data.")

st.dataframe(
    profiles[["name", "n_users"] + feature_keys], hide_index=True, use_container_width=True,
    column_config={
        "name": "Segment",
        "n_users": st.column_config.NumberColumn("Customers", format="%d"),
        "n_tx": st.column_config.NumberColumn("Avg. transactions", format="%.0f"),
        "avg_amount": st.column_config.NumberColumn("Avg. amount (USD)", format="$%.2f"),
        "total_amount": st.column_config.NumberColumn("Avg. total amount (USD)", format="$%.0f"),
        "online_share": st.column_config.NumberColumn("Avg. online share", format="%.3f"),
        "n_categories": st.column_config.NumberColumn("Avg. categories", format="%.1f"),
        "n_merchants": st.column_config.NumberColumn("Avg. merchants", format="%.0f"),
        "active_days": st.column_config.NumberColumn("Avg. active days", format="%.0f"),
    })

# ---------------------------------------------------------------- 3 + 4. scatter and choice of K
left, right = st.columns([2, 1])

with left:
    st.subheader("Customers")
    if users.empty:
        st.info("No customers match the filters. Lower the minimum number of transactions.")
    else:
        # Log scale cannot show 0 or negative values, so it is only used when
        # all values on that axis are above 0.
        log_x = log_scale and (users[x_col] > 0).all()
        log_y = log_scale and (users[y_col] > 0).all()
        if log_scale and (not log_x or not log_y):
            st.caption("Axes containing zero values use a linear scale.")
        fig = px.scatter(users, x=x_col, y=y_col, color="name", color_discrete_map=color_map,
                         category_orders={"name": names}, log_x=log_x, log_y=log_y,
                         hover_data={"user_id": True, "name": False}, opacity=0.6)
        fig.update_traces(marker=dict(size=6))
        fig.update_xaxes(title=FEATURES[x_col], **(log_ticks(users[x_col]) if log_x else {}))
        fig.update_yaxes(title=FEATURES[y_col], **(log_ticks(users[y_col]) if log_y else {}))
        st.plotly_chart(style(fig, height=420), use_container_width=True)
        st.caption(f"One point per customer ({len(users):,} shown). K-means uses all seven "
                   "features at once, so segments can overlap when only two are shown.")

with right:
    st.subheader("Choice of K")
    if k_scores.empty:
        st.info("No silhouette scores yet (collection `segment_k_scores`).")
    else:
        k_scores = k_scores.sort_values("k")
        # The chosen K is orange, the others blue
        fig = go.Figure(go.Bar(
            x=k_scores.k.astype(str), y=k_scores.silhouette,
            marker_color=[ORANGE if c else BLUE for c in k_scores.chosen],
            text=k_scores.silhouette, texttemplate="%{text:.3f}", textposition="outside",
            cliponaxis=False,
            hovertemplate="K = %{x}: silhouette %{y:.3f}<extra></extra>"))
        fig.update_xaxes(title="Number of segments (K)", type="category")
        fig.update_yaxes(title=None)
        st.plotly_chart(style(fig, height=420), use_container_width=True)
        st.caption("Silhouette score for every K that was tested. "
                   "The K with the highest score (orange) is used.")

# ---------------------------------------------------------------- 5. customer table
st.subheader("Customer table")
if users.empty:
    st.stop()

table = users.sort_values("total_amount", ascending=False)[["user_id", "segment", "name"] + feature_keys]
st.dataframe(
    table, hide_index=True, use_container_width=True, height=380,
    column_config={
        "user_id": "User",
        "name": "Segment",
        "n_tx": st.column_config.NumberColumn("Transactions", format="%d"),
        "avg_amount": st.column_config.NumberColumn("Average amount (USD)", format="$%.2f"),
        "total_amount": st.column_config.NumberColumn("Total amount (USD)", format="$%.0f"),
        # Bar from 0 to 1 so online-heavy customers stand out
        "online_share": st.column_config.ProgressColumn("Online share", format="%.2f",
                                                        min_value=0.0, max_value=1.0),
        "n_categories": st.column_config.NumberColumn("Categories", format="%d"),
        "n_merchants": st.column_config.NumberColumn("Merchants", format="%d"),
        "active_days": st.column_config.NumberColumn("Active days", format="%d"),
    })
st.download_button("Download CSV", table.rename(columns={"name": "segment_label"}).to_csv(index=False),
                   file_name="customer_segments.csv", mime="text/csv")
