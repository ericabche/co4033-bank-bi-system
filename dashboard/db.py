"""MongoDB access shared by all dashboard pages."""
import os
import pandas as pd
import streamlit as st
from pymongo import MongoClient


@st.cache_resource
def _client():
    return MongoClient(os.getenv("MONGO_URI", "mongodb://localhost:27017"))


@st.cache_data(ttl=300)
def load(collection: str, query: dict | None = None, warn: bool = True) -> pd.DataFrame:
    db = _client()[os.getenv("MONGO_DB", "bank_bi")]
    df = pd.DataFrame(list(db[collection].find(query or {}, {"_id": 0})))
    if df.empty and warn:
        st.warning(f"No data in '{collection}' yet. Run the Spark pipeline first.")
    return df


def year_filter(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Sidebar year filter reused on every page."""
    if df.empty or "year" not in df:
        return df
    years = sorted(df["year"].unique())
    chosen = st.sidebar.multiselect("Year", years, default=years[-3:], key=key)
    return df[df["year"].isin(chosen)] if chosen else df
