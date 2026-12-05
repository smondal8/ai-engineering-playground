"""Shared Streamlit UI helpers for readable typography and HTML tables."""

import pandas as pd
import streamlit as st


def render_table(
    df: pd.DataFrame,
    include_index: bool = False,
    max_height_px: int = 440,
) -> None:
    """Render a DataFrame as an accessible HTML table that scales with page typography."""
    table_html = df.to_html(index=include_index, escape=True, border=0)
    st.html(
        f'<div class="pg-table-wrap" style="max-height:{max_height_px}px;">'
        f"{table_html}"
        f"</div>"
    )
