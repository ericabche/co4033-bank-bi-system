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
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from db import load
import assistant   # AI analyst box (dashboard/assistant.py)

st.set_page_config(page_title="Bank BI – Segments", page_icon=":bank:", layout="wide")

# ---------------------------------------------------------------- settings
# Same blue and orange as on the other pages, plus four more colours so that
# up to six segments each get their own colour. A segment keeps its colour in
# every chart on the page.
BLUE, ORANGE = "#2a78d6", "#eb6834"
SEGMENT_COLORS = [BLUE, ORANGE, "#1f9e89", "#8a5cd6", "#d4a017", "#6b7280"]

# Names for the segments of the full dataset (K = 3, chosen by the silhouette score).
# Segments are numbered by total amount (0 = highest), so the numbers are stable.
# The names only fit K = 3. If the job picks another K, the page falls back to
# "Segment 0", "Segment 1", ... and these names are not used.
NAMED_K = 3
SEGMENT_LABELS = {
    0: "Heavy online users",       # most transactions per day, online share far above average
    1: "Core in-store customers",  # large, steady customers who mostly pay in a shop
    2: "Short-history customers",  # only about 95 active days, against about 4,600 for the others
}

# What each name promises, as (feature, minimum difference from the average customer).
# The AI analyst warns when the current numbers do not support a name,
# e.g. after the job has run on other data.
LABEL_CHECKS = {
    0: ("online_share", 0.20),    # online share at least 20 % above average
    2: ("active_days", -0.50),    # active days at least 50 % below average
}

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


def segment_name(number: int, k: int) -> str:
    """Text label for a segment, e.g. "0 · Heavy online users".

    Text (not a number) makes Plotly use a separate colour per segment.
    """
    number = int(number)
    if k == NAMED_K and number in SEGMENT_LABELS:
        return f"{number} · {SEGMENT_LABELS[number]}"
    return f"Segment {number}"


def log_ticks(values: pd.Series) -> dict:
    """Axis settings so a log axis only shows 10, 100, 1k, 10k ... (no 2, 5, 8 in between)."""
    low, high = int(np.floor(np.log10(values.min()))), int(np.ceil(np.log10(values.max())))
    powers = [10 ** e for e in range(low, high + 1)]
    return dict(tickmode="array", tickvals=powers, ticktext=[f"{v:,.0f}" for v in powers])


# ---------------------------------------------------------------- data
st.title("Segments")
st.caption("Customers grouped by how they use their cards. K-means puts customers with "
           "similar behaviour in the same segment. Segment 0 spends the most in total, "
           "the last segment the least. For: marketing and product teams.")
ai_slot = assistant.slot()   # filled at the end of the page, when all numbers are known

# Stop if the job has not run yet (load() shows a warning)
profiles = load("segment_profiles")
users_all = load("user_segments")
if profiles.empty or users_all.empty:
    st.stop()
k_scores = load("segment_k_scores")    # may be empty with old demo data

profiles = profiles.sort_values("segment").reset_index(drop=True)
n_segments = len(profiles)
profiles["name"] = profiles.segment.map(lambda n: segment_name(n, n_segments))
users_all["name"] = users_all.segment.map(lambda n: segment_name(n, n_segments))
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

# No segment chosen = show all (an empty page helps nobody)
users = users_all[users_all.name.isin(chosen or names) & (users_all.n_tx >= min_tx)]

# ---------------------------------------------------------------- 1. key numbers
largest = profiles.loc[profiles.n_users.idxmax()]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{len(users_all):,}")
c2.metric("Segments (K)", f"{len(profiles)}")
c3.metric("Largest segment", largest["name"],
          f"{largest.n_users / profiles.n_users.sum():.0%} of customers", delta_color="off")
if not k_scores.empty and "chosen" in k_scores:
    best = k_scores[k_scores.chosen].iloc[0]
    c4.metric("Silhouette score", f"{best.silhouette:.3f}",
              help="How well separated the segments are. From -1 to 1, higher is better. "
                   "Above about 0.5 means clear groups, around 0.25–0.5 means the groups overlap.")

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
    relative = profiles.set_index("name")[feature_keys].div(overall).sub(1)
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
               "+50 % means 50 % higher than the average of all customers.")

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

# ---------------------------------------------------------------- 2b. what the bank can do
# For business users: one card per segment with who they are and a suggested action.
# The text is a suggestion to discuss, not a result of the analysis.
SEGMENT_ACTIONS = {
    "Heavy online users": ("{online:.0%} of their payments are online, far more than other customers.",
                           "Offer safe online-payment features and watch online fraud closely."),
    "Core in-store customers": ("The largest, steady group. They mostly pay in shops.",
                                "Keep them: reward everyday shop purchases."),
    "Short-history customers": ("Only about {days:.0f} active days in the data.",
                                "Welcome and activation offers. Do not judge them yet: there is too little data."),
}
st.subheader("What the bank can do with the segments")
action_cols = st.columns(len(profiles))
for col, (_, seg) in zip(action_cols, profiles.iterrows()):
    base = seg["name"].split("·", 1)[-1].strip()
    who, action = SEGMENT_ACTIONS.get(base, ("", ""))
    with col.container(border=True):
        st.markdown(f"**{seg['name']}**")
        st.caption(f"{int(seg.n_users):,} customers ({seg.n_users / profiles.n_users.sum():.0%})")
        if who:
            st.write(who.format(online=seg.online_share, days=seg.active_days))
            st.markdown(f"**Action:** {action}")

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
        fig = px.scatter(users, x=x_col, y=y_col, color="name", color_discrete_map=color_map,
                         category_orders={"name": names}, log_x=log_x, log_y=log_y,
                         hover_data={"user_id": True, "name": False}, opacity=0.6)
        fig.update_traces(marker=dict(size=6))
        fig.update_xaxes(title=FEATURES[x_col], **(log_ticks(users[x_col]) if log_x else {}))
        fig.update_yaxes(title=FEATURES[y_col], **(log_ticks(users[y_col]) if log_y else {}))
        st.plotly_chart(style(fig, height=420), use_container_width=True)
        st.caption(f"One point per customer ({len(users):,} shown). K-means uses all seven "
                   "features at once, so segments can overlap when only two are shown. "
                   "Try Online share on the X axis to separate the two large segments.")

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
    st.info("No customers match the filters.")
else:
    table = users.sort_values("total_amount", ascending=False)[["user_id", "name"] + feature_keys]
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
    st.download_button("Download CSV", table.rename(columns={"name": "segment"}).to_csv(index=False),
                       file_name="customer_segments.csv", mime="text/csv")

# ---------------------------------------------------------------- AI analyst
# Everything the page shows, with the current filters, for the AI analyst box at the top.
# Only segment averages are sent, never single customers.
# Warnings are calculated here, so the language model does not have to judge the numbers itself.
quality = []
silhouette = None
if not k_scores.empty and "chosen" in k_scores:
    silhouette = float(k_scores[k_scores.chosen].iloc[0].silhouette)
    if silhouette < 0.25:
        quality.append(f"Silhouette {silhouette:.3f} is below 0.25: there are hardly any real groups; "
                       "the segments are mostly an arbitrary split of one cloud of customers.")
    elif silhouette < 0.5:
        quality.append(f"Silhouette {silhouette:.3f} (0.25-0.5): the segments overlap a lot; "
                       "treat them as rough groups, not clear customer types.")

# Features where no segment is more than 5 % away from the average customer
flat = [FEATURES[f] for f in feature_keys if relative[f].abs().max() < 0.05]
if flat:
    quality.append("The segments hardly differ (all within 5 % of the average customer) on: "
                   + ", ".join(flat) + ". Do not explain differences in these features.")

# Does each segment name still fit the numbers?
if n_segments == NAMED_K:
    for number, (feature, needed) in LABEL_CHECKS.items():
        name = segment_name(number, n_segments)
        if name in relative.index:
            actual = relative.loc[name, feature]
            if (needed > 0 and actual < needed) or (needed < 0 and actual > needed):
                quality.append(f"The name '{name}' is not supported by the current numbers: "
                               f"{FEATURES[feature]} is {actual:+.0%} vs. the average customer "
                               f"(the name assumes at least {needed:+.0%}).")
if len(users_all) < 1500:
    quality.append(f"Only {len(users_all):,} customers. The full dataset has 2,000, so this is "
                   "probably sample or demo data.")

ai_context = {
    "page_description": "K-means customer segments built from seven features per customer. "
                        "Segment 0 has the highest average total amount, the last segment the lowest.",
    "filters": {"segments": chosen or names, "minimum_transactions_per_customer": min_tx,
                "scatter_x": FEATURES[x_col], "scatter_y": FEATURES[y_col], "log_scale": log_scale},
    "customers_total": len(users_all),
    "customers_shown_after_filters": len(users),
    "number_of_segments_K": n_segments,
    "silhouette_of_chosen_K": silhouette,
    "silhouette_by_K": assistant.records(k_scores, ["k", "silhouette", "chosen"])
                       if not k_scores.empty else [],
    "largest_segment": {"name": largest["name"], "customers": int(largest.n_users),
                        "share": f"{largest.n_users / profiles.n_users.sum():.0%}"},
    "segment_profiles_averages": assistant.records(profiles, ["name", "n_users"] + feature_keys),
    "difference_from_average_customer": {
        name: {FEATURES[f]: f"{v:+.0%}" for f, v in row.items()}
        for name, row in relative.iterrows()},
    "data_quality": quality,
}

assistant.render("segments", ai_context, ai_slot)
