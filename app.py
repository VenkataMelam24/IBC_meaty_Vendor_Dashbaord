from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.app_config import load_app_config
from utils.data_loader import load_credits_data, load_orders_data
from utils.data_model import (
    build_credits_table,
    build_invoices_table,
    build_orders_table,
    build_products_table,
    build_procurement_events_clean,
    summarize_procurement_events_clean,
)
from utils.metrics_builder import (
    MAIN_FINANCE_KPI_COLUMNS,
    monthly_credits_summary,
    monthly_effective_spend_summary,
    monthly_order_volume_summary,
    monthly_price_change_trend_summary,
    price_consistency_analysis,
    product_analysis_summary,
    product_effective_spend_summary,
    product_quantity_share_summary,
    procurement_kpi_summary,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
SUPPORTED_EXTENSIONS = [".csv", ".xlsx", ".xls"]
MODEL_CACHE_SCHEMA_VERSION = "2026-04-06-procurement-events-v4"
PRODUCT_SHARE_COLORS = [
    "#F5C97A",
    "#4A9B7F",
    "#E8956D",
    "#C75B5B",
    "#88A7D6",
    "#A88BC2",
]
PLOTLY_CHART_CONFIG = {
    "displayModeBar": False,
    "responsive": True,
    "scrollZoom": False,
}
VISUAL_CARD_HEIGHT = 510


def find_local_data_file(stem: str) -> Path:
    for extension in SUPPORTED_EXTENSIONS:
        candidate = DATA_DIR / f"{stem}{extension}"
        if candidate.exists():
            return candidate
    supported = ", ".join(f"{stem}{extension}" for extension in SUPPORTED_EXTENSIONS)
    raise FileNotFoundError(
        f"Could not find a configured source or local file for {stem}. "
        f"Expected one of: {supported} in {DATA_DIR}"
    )


def resolve_source(configured_source: str | None, stem: str) -> str:
    if configured_source:
        return configured_source
    return str(find_local_data_file(stem))


@st.cache_data(show_spinner=False)
def load_dashboard_tables(cache_schema_version: str = MODEL_CACHE_SCHEMA_VERSION):
    # Load the two raw sources from config URLs first, then fall back to local files.
    _ = cache_schema_version
    app_config = load_app_config()
    orders_source = resolve_source(app_config.orders_url, "orders_raw")
    credits_source = resolve_source(app_config.credits_url, "credits_raw")

    raw_orders_df = load_orders_data(orders_source)
    raw_credits_df = load_credits_data(credits_source)

    invoices_df = build_invoices_table(raw_orders_df)
    orders_df = build_orders_table(raw_orders_df)
    credits_df = build_credits_table(raw_credits_df)
    products_df = build_products_table(orders_df, credits_df)
    procurement_events_df = build_procurement_events_clean(raw_orders_df, raw_credits_df)
    model_debug = summarize_procurement_events_clean(procurement_events_df)
    model_debug["raw_orders_row_count"] = int(len(raw_orders_df))
    model_debug["raw_credits_row_count"] = int(len(raw_credits_df))
    return invoices_df, orders_df, products_df, credits_df, procurement_events_df, model_debug


def format_currency(value: float | int) -> str:
    return f"€{float(value):,.2f}"


def format_integer(value: float | int) -> str:
    return f"{int(round(float(value))):,}"


def format_percentage(value: float | int) -> str:
    return f"{float(value):.1f}%"


def format_quantity(value: float | int) -> str:
    numeric_value = float(value)
    if pd.isna(numeric_value):
        return "—"
    if abs(numeric_value - round(numeric_value)) < 1e-9:
        return f"{int(round(numeric_value)):,}"
    return f"{numeric_value:,.1f}"


def format_percentage_or_na(value: float | int | None) -> str:
    if value is None:
        return "N/A"
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if numeric_value != numeric_value:
        return "N/A"
    return f"{numeric_value:.1f}%"


def format_order_frequency(value: float | int) -> str:
    return f"{float(value):.1f}/mo"


def format_compact_euro(value: float | int) -> str:
    numeric_value = float(value)
    sign = "-" if numeric_value < 0 else ""
    absolute_value = abs(numeric_value)

    if absolute_value >= 1_000_000:
        return f"{sign}€{absolute_value / 1_000_000:.1f}m"
    if absolute_value >= 1_000:
        return f"{sign}€{absolute_value / 1_000:.1f}k"
    return f"{sign}€{absolute_value:,.0f}"


def _apply_plotly_theme(
    fig: go.Figure,
    *,
    height: int,
    margin: dict[str, int] | None = None,
    showlegend: bool = False,
    hovermode: str = "closest",
) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="#FFF8F0",
        plot_bgcolor="#FFF8F0",
        font={"color": "#5C4A2A", "size": 12},
        margin=margin or {"l": 20, "r": 20, "t": 20, "b": 20},
        showlegend=showlegend,
        hovermode=hovermode,
        hoverlabel={
            "bgcolor": "#FFF8F0",
            "bordercolor": "#E6D5BB",
            "font": {"color": "#5C4A2A", "size": 12},
        },
    )
    return fig


def _style_plotly_axes(
    fig: go.Figure,
    *,
    x_tickangle: int = 0,
    x_tickformat: str | None = None,
    x_tickprefix: str | None = None,
    y_tickformat: str | None = None,
    y_tickprefix: str | None = None,
    integer_y: bool = False,
) -> go.Figure:
    x_axis_config: dict[str, object] = {
        "showgrid": False,
        "linecolor": "#E6D5BB",
        "tickcolor": "#E6D5BB",
        "ticks": "outside",
        "tickfont": {"color": "#5C4A2A", "size": 11},
        "tickangle": x_tickangle,
        "automargin": True,
        "zeroline": False,
    }
    if x_tickformat is not None:
        x_axis_config["tickformat"] = x_tickformat
    if x_tickprefix is not None:
        x_axis_config["tickprefix"] = x_tickprefix
    fig.update_xaxes(**x_axis_config)
    y_axis_config: dict[str, object] = {
        "showgrid": True,
        "gridcolor": "rgba(235, 221, 199, 0.72)",
        "linecolor": "#E6D5BB",
        "tickcolor": "#E6D5BB",
        "ticks": "outside",
        "tickfont": {"color": "#5C4A2A", "size": 11},
        "automargin": True,
        "zeroline": False,
    }
    if y_tickformat is not None:
        y_axis_config["tickformat"] = y_tickformat
    if y_tickprefix is not None:
        y_axis_config["tickprefix"] = y_tickprefix
    if integer_y:
        y_axis_config["dtick"] = 1
    fig.update_yaxes(**y_axis_config)
    return fig


def get_dashboard_date_bounds(invoices_df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    invoice_dates = pd.to_datetime(invoices_df.get("invoice_date"), errors="coerce").dropna()
    if invoice_dates.empty:
        today = pd.Timestamp.today().normalize()
        return today, today
    return invoice_dates.min().normalize(), invoice_dates.max().normalize()


def normalize_date_range_selection(
    selection,
    default_from: pd.Timestamp,
    default_to: pd.Timestamp,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    if isinstance(selection, (tuple, list)):
        values = [pd.Timestamp(value).normalize() for value in selection if value is not None]
        if len(values) >= 2:
            start_date, end_date = values[0], values[1]
        elif len(values) == 1:
            start_date = end_date = values[0]
        else:
            start_date, end_date = default_from, default_to
    elif selection is not None:
        start_date = end_date = pd.Timestamp(selection).normalize()
    else:
        start_date, end_date = default_from, default_to

    if start_date > end_date:
        start_date, end_date = end_date, start_date
    return start_date, end_date


def reset_dashboard_date_filter(default_from: pd.Timestamp, default_to: pd.Timestamp) -> None:
    st.session_state["dashboard_from_date"] = default_from.date()
    st.session_state["dashboard_to_date"] = default_to.date()


def refresh_dashboard_data() -> None:
    load_dashboard_tables.clear()
    st.session_state["dashboard_last_refresh_utc"] = pd.Timestamp.utcnow().isoformat()


def apply_dashboard_date_filter(
    invoices_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    credits_df: pd.DataFrame,
    procurement_events_df: pd.DataFrame,
    *,
    from_date: pd.Timestamp,
    to_date: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    invoice_dates = pd.to_datetime(invoices_df.get("invoice_date"), errors="coerce")
    invoice_mask = invoice_dates.between(from_date, to_date, inclusive="both")
    filtered_invoices_df = invoices_df.loc[invoice_mask].copy()

    filtered_invoice_nos = set(filtered_invoices_df["invoice_no"].dropna())
    filtered_orders_df = orders_df.loc[orders_df["invoice_no"].isin(filtered_invoice_nos)].copy()
    filtered_procurement_events_df = procurement_events_df.loc[
        procurement_events_df["invoice_no"].isin(filtered_invoice_nos)
    ].copy()

    credit_reporting_date = pd.to_datetime(credits_df.get("related_invoice_date"), errors="coerce")
    fallback_credit_date = pd.to_datetime(credits_df.get("credit_date"), errors="coerce")
    credit_reporting_date = credit_reporting_date.where(credit_reporting_date.notna(), fallback_credit_date)
    credit_mask = credit_reporting_date.between(from_date, to_date, inclusive="both")
    if "reference_invoice_no" in credits_df.columns:
        credit_mask = credit_mask | credits_df["reference_invoice_no"].isin(filtered_invoice_nos)
    filtered_credits_df = credits_df.loc[credit_mask].copy()

    filtered_products_df = build_products_table(filtered_orders_df, filtered_credits_df)
    filter_debug = {
        "selected_from_date": from_date.date().isoformat(),
        "selected_to_date": to_date.date().isoformat(),
        "date_field": "invoice_date",
        "filtered_row_count": int(len(filtered_procurement_events_df)),
        "filtered_invoice_count": int(len(filtered_invoices_df)),
    }
    return (
        filtered_invoices_df,
        filtered_orders_df,
        filtered_credits_df,
        filtered_products_df,
        filtered_procurement_events_df,
        filter_debug,
    )


def apply_header_layout_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --page-bg: #FDF6EC;
            --card-bg: #FFF8F0;
            --kpi-bg: #FDEAC8;
            --accent: #F5C97A;
            --warning: #E8956D;
            --success: #4A9B7F;
            --danger: #C75B5B;
            --text: #5C4A2A;
            --visual-card-border: rgba(92, 74, 42, 0.11);
            --visual-card-shadow: 0 10px 24px rgba(92, 74, 42, 0.06);
            --visual-card-radius: 16px;
        }

        html, body, [class*="css"] {
            color: var(--text);
        }

        .stApp,
        .stApp [data-testid="stAppViewContainer"],
        .stApp [data-testid="stAppViewContainer"] .main {
            background: var(--page-bg);
            color: var(--text);
        }

        .stApp [data-testid="stHeader"] {
            background: rgba(253, 246, 236, 0.88);
        }

        .stApp [data-testid="stAppViewContainer"] .main .block-container {
            padding-top: 0.35rem;
            padding-left: 1.25rem;
            padding-right: 1.25rem;
        }

        .stApp h1 {
            margin-top: -0.1rem;
            margin-bottom: 1.1rem;
            padding-top: 0;
            color: var(--text);
            font-size: 2.1rem;
            line-height: 1.08;
        }

        .dashboard-filter-label {
            color: rgba(92, 74, 42, 0.74);
            font-size: 0.8rem;
            font-weight: 650;
            line-height: 1.2;
            text-align: right;
            margin: 0.12rem 0 0.2rem 0;
        }

        .dashboard-title-refresh-spacer {
            height: 0.12rem;
        }

        .dashboard-filter-button-spacer {
            height: 1.62rem;
        }

        [data-testid="stButton"] button,
        [data-testid="stButton"] button p,
        [data-testid="stButton"] button span {
            color: #FFFFFF !important;
        }

        .kpi-card {
            background: linear-gradient(180deg, rgba(255, 248, 240, 0.98), rgba(255, 244, 234, 0.96));
            border: 1px solid rgba(92, 74, 42, 0.09);
            border-radius: 16px;
            padding: 0.72rem 0.88rem 0.7rem 0.88rem;
            min-height: 126px;
            box-shadow: 0 10px 24px rgba(92, 74, 42, 0.07);
            display: flex;
            flex-direction: column;
        }

        .kpi-card.finance-card {
            border-color: rgba(245, 201, 122, 0.38);
            box-shadow: 0 14px 30px rgba(92, 74, 42, 0.09);
        }

        .kpi-card.finance-gross {
            background: linear-gradient(180deg, rgba(253, 234, 200, 0.98), rgba(250, 228, 190, 0.94));
        }

        .kpi-card.finance-credit {
            background: linear-gradient(180deg, rgba(255, 244, 242, 0.98), rgba(255, 240, 236, 0.96));
            border-color: rgba(199, 91, 91, 0.18);
        }

        .kpi-card.finance-effective {
            background: linear-gradient(180deg, rgba(240, 249, 245, 0.98), rgba(235, 246, 241, 0.96));
            border-color: rgba(74, 155, 127, 0.20);
        }

        .kpi-card .kpi-label {
            color: rgba(92, 74, 42, 0.82);
            font-size: 0.96rem;
            font-weight: 600;
            line-height: 1.3;
            margin-bottom: 0.58rem;
        }

        .kpi-card .kpi-value {
            color: var(--text);
            font-size: 1.84rem;
            font-weight: 700;
            line-height: 1.02;
            letter-spacing: -0.02em;
            margin-bottom: 0.32rem;
        }

        .kpi-card.finance-card .kpi-value {
            font-size: 2.12rem;
        }

        .kpi-card.compact-card {
            padding: 0.62rem 0.74rem 0.6rem 0.74rem;
            min-height: 118px;
        }

        .kpi-card.compact-card .kpi-label {
            margin-bottom: 0.48rem;
        }

        .kpi-card.compact-card .kpi-value {
            font-size: 1.72rem;
            margin-bottom: 0.24rem;
        }

        .kpi-card.compact-card .kpi-note {
            font-size: 0.81rem;
        }

        .kpi-card .kpi-note {
            color: rgba(92, 74, 42, 0.68);
            font-size: 0.85rem;
            line-height: 1.2;
            margin-top: auto;
        }

        .kpi-accent-gold .kpi-value {
            color: var(--accent);
        }

        .finance-credit .kpi-value,
        .kpi-accent-danger .kpi-value {
            color: var(--danger);
        }

        .finance-effective .kpi-value,
        .kpi-accent-success .kpi-value {
            color: var(--success);
        }

        .kpi-accent-warning .kpi-value {
            color: var(--warning);
        }

        .stApp [data-testid="stExpander"] {
            background: rgba(255, 248, 240, 0.82);
            border: 1px solid rgba(92, 74, 42, 0.08);
            border-radius: 14px;
            box-shadow: 0 8px 18px rgba(92, 74, 42, 0.05);
        }

        .stApp [data-testid="stExpander"] details summary p,
        .stApp [data-testid="stExpander"] p,
        .stApp [data-testid="stExpander"] div {
            color: var(--text);
        }

        .kpi-row-gap {
            height: 0.18rem;
            margin-top: -0.28rem;
        }

        .kpi-card.issue-overview {
            background: linear-gradient(180deg, rgba(255, 248, 240, 0.98), rgba(255, 244, 234, 0.96));
            border-color: rgba(232, 149, 109, 0.22);
        }

        .issue-overview-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.7rem;
            margin-top: auto;
        }

        .issue-overview-metric {
            background: rgba(253, 234, 200, 0.34);
            border: 1px solid rgba(232, 149, 109, 0.16);
            border-radius: 12px;
            padding: 0.52rem 0.58rem;
        }

        .issue-overview-metric-label {
            color: rgba(92, 74, 42, 0.72);
            font-size: 0.78rem;
            line-height: 1.15;
            margin-bottom: 0.28rem;
        }

        .issue-overview-metric-value {
            color: var(--warning);
            font-size: 1.38rem;
            font-weight: 700;
            line-height: 1.02;
            letter-spacing: -0.02em;
        }

        .section-title {
            color: var(--text);
            font-size: 1.32rem;
            font-weight: 700;
            margin: 1rem 0 0.78rem 0;
        }

        .chart-title {
            color: var(--text);
            font-size: 1.02rem;
            font-weight: 650;
            margin: 0 0 0.18rem 0;
        }

        .chart-subtitle {
            color: rgba(92, 74, 42, 0.70);
            font-size: 0.83rem;
            margin: 0 0 0.38rem 0;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(180deg, rgba(255, 248, 240, 0.98), rgba(255, 244, 234, 0.96));
            border: 1px solid var(--visual-card-border);
            border-radius: var(--visual-card-radius);
            box-shadow: var(--visual-card-shadow);
            padding: 0.3rem 0.56rem 0.5rem 0.56rem;
        }

        .section-subtitle {
            color: rgba(92, 74, 42, 0.70);
            font-size: 0.84rem;
            margin: -0.45rem 0 0.58rem 0;
        }

        .product-analysis-gap {
            height: 1.08rem;
        }

        .product-analysis-title {
            color: var(--text);
            font-size: 1.32rem;
            font-weight: 700;
            margin: 0.26rem 0 0.56rem 0;
        }

        .product-analysis-title-spacer {
            visibility: hidden;
        }

        .panel-card-header-shell {
            background: linear-gradient(180deg, rgba(255, 248, 240, 0.99), rgba(255, 244, 234, 0.98));
            padding: 0.1rem 0 0.52rem 0;
            margin: 0 0 0.22rem 0;
            border-bottom: 1px solid rgba(92, 74, 42, 0.11);
        }

        .product-analysis-sticky-shell {
            position: sticky;
            top: 0;
            z-index: 8;
        }

        .product-analysis-sticky-title {
            color: var(--text);
            font-size: 1rem;
            font-weight: 700;
            line-height: 1.2;
            margin: 0 0 0.45rem 0;
        }

        .product-analysis-sticky-header {
            display: grid;
            grid-template-columns: minmax(0, 2.25fr) minmax(96px, 1fr) minmax(96px, 1fr) minmax(136px, 1.25fr);
            gap: 1rem;
            align-items: end;
        }

        .product-analysis-sticky-header-cell {
            color: rgba(92, 74, 42, 0.72);
            font-size: 0.77rem;
            font-weight: 650;
            line-height: 1.2;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }

        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    column,
    label: str,
    value: str,
    note: str,
    *,
    finance: bool = False,
    accent_class: str = "",
) -> None:
    classes = ["kpi-card"]
    if finance:
        classes.append("finance-card")
    if accent_class:
        classes.append(accent_class)

    column.markdown(
        f"""
        <div class="{' '.join(classes)}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_issue_overview_card(
    column,
    *,
    orders_with_issues: str,
    issue_rate: str,
) -> None:
    column.markdown(
        f"""
        <div class="kpi-card issue-overview">
            <div class="kpi-label">Issues Overview</div>
            <div class="kpi-note">orders with issues and rate</div>
            <div class="issue-overview-grid">
                <div class="issue-overview-metric">
                    <div class="issue-overview-metric-label">Orders With Issues</div>
                    <div class="issue-overview-metric-value">{orders_with_issues}</div>
                </div>
                <div class="issue-overview-metric">
                    <div class="issue-overview-metric-label">Issue Rate</div>
                    <div class="issue-overview-metric-value">{issue_rate}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def build_monthly_effective_spend_chart(chart_df: pd.DataFrame):
    chart_data = chart_df.sort_values("month_start_date", na_position="last").reset_index(drop=True)
    category_order = chart_data["year_month_label"].tolist()
    fig = go.Figure()
    fig.add_bar(
        x=chart_data["year_month_label"],
        y=chart_data["effective_spend_after_credits"],
        marker={"color": "#F5C97A", "line": {"color": "#E7BC73", "width": 1.2}},
        text=[format_compact_euro(value) for value in chart_data["effective_spend_after_credits"]],
        texttemplate="<b>%{text}</b>",
        textposition="outside",
        cliponaxis=False,
        customdata=[[format_currency(value)] for value in chart_data["effective_spend_after_credits"]],
        hovertemplate="<b>Month</b>: %{x}<br><b>Effective spend</b>: %{customdata[0]}<extra></extra>",
    )
    _apply_plotly_theme(
        fig,
        height=402,
        margin={"l": 22, "r": 22, "t": 24, "b": 64},
    )
    _style_plotly_axes(fig, x_tickangle=34, y_tickformat="~s", y_tickprefix="€")
    fig.update_xaxes(categoryorder="array", categoryarray=category_order)
    fig.update_layout(bargap=0.42, uniformtext_minsize=10, uniformtext_mode="hide")
    return fig


def build_top_products_effective_spend_chart(chart_df: pd.DataFrame):
    chart_data = chart_df.sort_values("effective_spend_after_credits", ascending=True, na_position="last").reset_index(drop=True)
    fig = go.Figure()
    fig.add_bar(
        x=chart_data["effective_spend_after_credits"],
        y=chart_data["product_standard_name"],
        orientation="h",
        marker={"color": "#E8956D", "line": {"color": "#D58460", "width": 1.1}},
        text=[format_compact_euro(value) for value in chart_data["effective_spend_after_credits"]],
        texttemplate="<b>%{text}</b>",
        textposition="outside",
        cliponaxis=False,
        customdata=[
            [format_currency(effective), format_currency(gross), format_currency(credits)]
            for effective, gross, credits in zip(
                chart_data["effective_spend_after_credits"],
                chart_data["gross_spend"],
                chart_data["credits_received"],
            )
        ],
        hovertemplate=(
            "<b>Product</b>: %{y}<br>"
            "<b>Effective spend</b>: %{customdata[0]}<br>"
            "<b>Gross spend</b>: %{customdata[1]}<br>"
            "<b>Credits</b>: %{customdata[2]}<extra></extra>"
        ),
    )
    _apply_plotly_theme(
        fig,
        height=402,
        margin={"l": 28, "r": 52, "t": 24, "b": 32},
    )
    _style_plotly_axes(fig, x_tickformat="~s", x_tickprefix="€")
    fig.update_xaxes(showgrid=True, gridcolor="rgba(235, 221, 199, 0.72)")
    fig.update_yaxes(showgrid=False)
    fig.update_layout(uniformtext_minsize=10, uniformtext_mode="hide")
    return fig


def build_monthly_orders_chart(chart_df: pd.DataFrame):
    chart_data = chart_df.sort_values("month_start_date", na_position="last").reset_index(drop=True)
    category_order = chart_data["year_month_label"].tolist()
    fig = go.Figure()
    fig.add_scatter(
        x=chart_data["year_month_label"],
        y=chart_data["total_orders"],
        mode="lines+markers+text",
        line={"color": "#4A9B7F", "width": 2.5},
        marker={"size": 8, "color": "#FFF8F0", "line": {"color": "#4A9B7F", "width": 2.1}},
        text=[f"<b>{int(value)}</b>" for value in chart_data["total_orders"]],
        textposition="top center",
        customdata=[[format_integer(value)] for value in chart_data["total_orders"]],
        hovertemplate="<b>Month</b>: %{x}<br><b>Orders</b>: %{customdata[0]}<extra></extra>",
    )
    _apply_plotly_theme(
        fig,
        height=402,
        margin={"l": 22, "r": 22, "t": 24, "b": 64},
    )
    _style_plotly_axes(fig, x_tickangle=34, integer_y=True)
    fig.update_xaxes(categoryorder="array", categoryarray=category_order)
    return fig


def build_monthly_credits_chart(chart_df: pd.DataFrame):
    chart_data = chart_df.sort_values("month_start_date", na_position="last").reset_index(drop=True)
    category_order = chart_data["year_month_label"].tolist()
    fig = go.Figure()
    fig.add_scatter(
        x=chart_data["year_month_label"],
        y=chart_data["credits_received"],
        mode="lines+markers+text",
        line={"color": "#C75B5B", "width": 2.5},
        marker={"size": 7.5, "color": "#FFF8F0", "line": {"color": "#C75B5B", "width": 2.0}},
        fill="tozeroy",
        fillcolor="rgba(232, 149, 109, 0.22)",
        text=[format_compact_euro(value) for value in chart_data["credits_received"]],
        texttemplate="<b>%{text}</b>",
        textposition="top center",
        customdata=[[format_currency(value)] for value in chart_data["credits_received"]],
        hovertemplate="<b>Month</b>: %{x}<br><b>Credits received</b>: %{customdata[0]}<extra></extra>",
    )
    _apply_plotly_theme(
        fig,
        height=402,
        margin={"l": 22, "r": 22, "t": 24, "b": 64},
    )
    _style_plotly_axes(fig, x_tickangle=34, y_tickformat="~s", y_tickprefix="€")
    fig.update_xaxes(categoryorder="array", categoryarray=category_order)
    return fig


def build_price_change_trend_chart(chart_df: pd.DataFrame):
    chart_data = chart_df.sort_values(
        ["month_start_date", "product_standard_name"],
        na_position="last",
    ).reset_index(drop=True)
    month_dimension = (
        chart_data[["month_start_date", "year_month_label"]]
        .drop_duplicates()
        .sort_values("month_start_date", na_position="last")
        .reset_index(drop=True)
    )
    x_positions = {
        row.year_month_label: index
        for index, row in enumerate(month_dimension.itertuples(index=False), start=0)
    }
    category_order = month_dimension["year_month_label"].tolist()
    product_names = chart_data["product_standard_name"].dropna().drop_duplicates().tolist()
    fig = go.Figure()

    for index, product_name in enumerate(product_names):
        product_rows = chart_data.loc[chart_data["product_standard_name"] == product_name].copy()
        product_rows = product_rows.sort_values("month_start_date", na_position="last")
        product_rows["previous_price"] = product_rows["plotted_unit_price"].shift(1)
        product_rows["next_price"] = product_rows["plotted_unit_price"].shift(-1)
        product_rows["is_label_point"] = (
            product_rows["previous_price"].isna()
            | product_rows["next_price"].isna()
            | (~np.isclose(product_rows["plotted_unit_price"], product_rows["previous_price"], equal_nan=True))
        )
        color = PRODUCT_SHARE_COLORS[index % len(PRODUCT_SHARE_COLORS)]
        label_positions = ["top center", "bottom center", "top right", "bottom left"]
        fig.add_scatter(
            x=product_rows["year_month_label"],
            y=product_rows["plotted_unit_price"],
            mode="lines+markers+text",
            name=product_name,
            line={"color": color, "width": 2.1},
            marker={"size": 8, "color": color, "line": {"color": "#FFF8F0", "width": 1.2}},
            text=[
                f"<b>€{float(value):.2f}</b>" if show_label else ""
                for value, show_label in zip(
                    product_rows["plotted_unit_price"],
                    product_rows["is_label_point"],
                )
            ],
            textposition=label_positions[index % len(label_positions)],
            textfont={"size": 10, "color": color},
            customdata=[[format_currency(value)] for value in product_rows["plotted_unit_price"]],
            hovertemplate=(
                f"<b>{product_name}</b><br>"
                "<b>Month</b>: %{x}<br>"
                "<b>Unit price</b>: %{customdata[0]}<extra></extra>"
            ),
        )

    y_values = chart_data["plotted_unit_price"].astype(float)
    if not y_values.empty:
        y_min = float(y_values.min())
        y_max = float(y_values.max())
        y_padding = max((y_max - y_min) * 0.22, 0.24)
        fig.update_yaxes(range=[max(0.0, y_min - y_padding * 0.35), y_max + y_padding])

    _apply_plotly_theme(
        fig,
        height=455,
        margin={"l": 28, "r": 24, "t": 60, "b": 56},
        showlegend=True,
        hovermode="closest",
    )
    _style_plotly_axes(fig, y_tickformat=".2f", y_tickprefix="€")
    fig.update_xaxes(tickangle=0, categoryorder="array", categoryarray=category_order)
    fig.update_layout(
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.03,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 8.5, "color": "#5C4A2A"},
            "itemwidth": 60,
            "itemsizing": "constant",
        }
    )
    return fig


def build_quantity_ordered_share_donut_chart(chart_df: pd.DataFrame):
    chart_data = chart_df.sort_values("total_ordered_qty", ascending=False, na_position="last").reset_index(drop=True)
    colors = [PRODUCT_SHARE_COLORS[index % len(PRODUCT_SHARE_COLORS)] for index in range(len(chart_data))]
    total_ordered_qty = float(chart_data["total_ordered_qty"].sum())
    fig = go.Figure()
    fig.add_pie(
        labels=chart_data["product_standard_name"],
        values=chart_data["total_ordered_qty"],
        hole=0.62,
        sort=False,
        marker={"colors": colors, "line": {"color": "#FFF8F0", "width": 3}},
        text=[
            f"{value:.1f}%" if value >= 4 else ""
            for value in chart_data["quantity_share_pct"]
        ],
        texttemplate="<b>%{text}</b>",
        textposition="inside",
        customdata=[
            [f"{format_quantity(qty)} kg", f"{share:.1f}%"]
            for qty, share in zip(chart_data["total_ordered_qty"], chart_data["quantity_share_pct"])
        ],
        hovertemplate=(
            "<b>%{label}</b><br>"
            "<b>Ordered quantity</b>: %{customdata[0]}<br>"
            "<b>Share</b>: %{customdata[1]}<extra></extra>"
        ),
        insidetextfont={"color": "#5C4A2A", "size": 14},
    )
    _apply_plotly_theme(
        fig,
        height=372,
        margin={"l": 14, "r": 14, "t": 16, "b": 14},
    )
    fig.update_layout(
        showlegend=False,
        annotations=[
            {
                "text": f"<b>{format_quantity(total_ordered_qty)} kg</b><br><span style='font-size:12px;color:#9A7D55'>total ordered</span>",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"color": "#5C4A2A", "size": 16},
            }
        ],
    )
    return fig


def render_quantity_share_summary_blocks(container, chart_df: pd.DataFrame) -> None:
    if chart_df.empty:
        container.info("No product quantity share data available.")
        return

    track_color = "#E3D6BE"
    for index, row in enumerate(chart_df.itertuples(index=False)):
        color = PRODUCT_SHARE_COLORS[index % len(PRODUCT_SHARE_COLORS)]
        top_row = container.columns([0.08, 0.66, 0.26], gap="small")
        top_row[0].markdown(
            f"<div style='width:12px;height:12px;border-radius:999px;background:{color};margin-top:0.48rem;'></div>",
            unsafe_allow_html=True,
        )
        top_row[1].markdown(f"**{row.product_standard_name}**")
        top_row[1].caption(f"{format_quantity(row.total_ordered_qty)} kg ordered")
        top_row[2].markdown(
            f"<div style='text-align:right;font-weight:700;color:{color};'>{float(row.quantity_share_pct):.1f}%</div>",
            unsafe_allow_html=True,
        )
        container.markdown(
            (
                f"<div style='background:{track_color};border-radius:999px;height:6px;"
                f"overflow:hidden;margin:0.1rem 0 0.8rem 0;'>"
                f"<div style='background:{color};width:{max(0.0, min(100.0, float(row.quantity_share_pct))):.1f}%;"
                f"height:100%;border-radius:999px;'></div></div>"
            ),
            unsafe_allow_html=True,
        )


def render_product_analysis_table(
    container,
    product_analysis_df: pd.DataFrame,
) -> None:
    if product_analysis_df.empty:
        container.info("No product analysis data available.")
        return

    container.markdown(
        """
        <div class="panel-card-header-shell product-analysis-sticky-shell">
            <div class="product-analysis-sticky-title">Product Level Breakdown</div>
            <div class="product-analysis-sticky-header">
                <div class="product-analysis-sticky-header-cell">Product</div>
                <div class="product-analysis-sticky-header-cell">Quantity Ordered</div>
                <div class="product-analysis-sticky-header-cell">Quantity Received</div>
                <div class="product-analysis-sticky-header-cell">Order Frequency</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    row_count = len(product_analysis_df)
    for index, row in enumerate(product_analysis_df.itertuples(index=False)):
        row_cols = container.columns([2.25, 1.0, 1.0, 1.25], gap="small")
        row_cols[0].markdown(f"**{row.product_standard_name}**")
        row_cols[1].markdown(f"**{format_quantity(row.quantity_ordered)}**")
        row_cols[2].markdown(f"**{format_quantity(row.quantity_received)}**")
        row_cols[3].markdown(f"**{row.ordering_frequency_pct:.0f}% of invoices**")
        row_cols[3].caption(
            f"{format_integer(row.orders_containing)} out of {format_integer(row.total_orders_in_scope)}"
        )
        if index < row_count - 1:
            container.divider()


def main() -> None:
    st.set_page_config(page_title="Procurement Dashboard", layout="wide")
    apply_header_layout_styles()

    try:
        (
            invoices_df,
            orders_df,
            products_df,
            credits_df,
            procurement_events_df,
            model_debug,
        ) = load_dashboard_tables(MODEL_CACHE_SCHEMA_VERSION)
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    default_from_date, default_to_date = get_dashboard_date_bounds(invoices_df)
    if "dashboard_from_date" not in st.session_state:
        st.session_state["dashboard_from_date"] = default_from_date.date()
    if "dashboard_to_date" not in st.session_state:
        st.session_state["dashboard_to_date"] = default_to_date.date()

    current_from = pd.Timestamp(st.session_state["dashboard_from_date"]).normalize()
    current_to = pd.Timestamp(st.session_state["dashboard_to_date"]).normalize()
    current_from = min(max(current_from, default_from_date), default_to_date)
    current_to = min(max(current_to, default_from_date), default_to_date)
    st.session_state["dashboard_from_date"] = current_from.date()
    st.session_state["dashboard_to_date"] = current_to.date()

    header_columns = st.columns([1.75, 1.05], gap="medium")
    title_columns = header_columns[0].columns([0.93, 0.07], gap="small")
    title_columns[0].markdown("<h1>IBC- The Meaty Pleasure Procurement Analysis</h1>", unsafe_allow_html=True)
    with title_columns[1]:
        st.markdown("<div class='dashboard-title-refresh-spacer'></div>", unsafe_allow_html=True)
        st.button(
            "↻",
            key="dashboard_refresh",
            help="Refresh latest data from Google Sheets",
            on_click=refresh_dashboard_data,
            use_container_width=True,
        )
    with header_columns[1]:
        st.markdown("<div class='dashboard-filter-label'>Reporting Period</div>", unsafe_allow_html=True)
        filter_columns = st.columns([1.0, 1.0, 0.82], gap="small")
        with filter_columns[0]:
            st.date_input(
                "From",
                key="dashboard_from_date",
                min_value=default_from_date.date(),
                max_value=default_to_date.date(),
            )
        with filter_columns[1]:
            st.date_input(
                "To",
                key="dashboard_to_date",
                min_value=default_from_date.date(),
                max_value=default_to_date.date(),
            )
        with filter_columns[2]:
            st.markdown("<div class='dashboard-filter-button-spacer'></div>", unsafe_allow_html=True)
            st.button(
                "Full Range",
                key="dashboard_full_range",
                use_container_width=True,
                on_click=reset_dashboard_date_filter,
                args=(default_from_date, default_to_date),
            )

    selected_from_date, selected_to_date = normalize_date_range_selection(
        (
            st.session_state["dashboard_from_date"],
            st.session_state["dashboard_to_date"],
        ),
        default_from_date,
        default_to_date,
    )
    (
        invoices_df,
        orders_df,
        credits_df,
        products_df,
        procurement_events_df,
        filter_debug,
    ) = apply_dashboard_date_filter(
        invoices_df,
        orders_df,
        credits_df,
        procurement_events_df,
        from_date=selected_from_date,
        to_date=selected_to_date,
    )
    print("Dashboard date filter debug:", filter_debug)

    kpis = procurement_kpi_summary(
        invoices_df,
        orders_df,
        products_df,
        credits_df,
        procurement_events_df,
    ).iloc[0]
    price_consistency = price_consistency_analysis(procurement_events_df)

    print(
        "Procurement events clean debug:",
        {
            "raw_orders_row_count": model_debug["raw_orders_row_count"],
            "raw_credits_row_count": model_debug["raw_credits_row_count"],
            "matched_gu_rows": model_debug["matched_gu_rows"],
            "quantity_corrected_rows": model_debug["quantity_corrected_rows"],
            "price_corrected_rows": model_debug["price_corrected_rows"],
            "full_reversal_rows": model_debug["full_reversal_rows"],
            "ambiguous_rows": model_debug["ambiguous_rows"],
        },
    )
    print("Procurement events sample rows:", model_debug["sample_rows"])

    print(
        "Price consistency debug:",
        {
            "kept_invoice_price_events": price_consistency["kept_invoice_price_events"],
            "replaced_price_events": price_consistency["replaced_price_events"],
            "excluded_ambiguous_gu_events": price_consistency["excluded_ambiguous_gu_events"],
            "total_cleaned_price_events": price_consistency["total_cleaned_price_events"],
            "valid_comparisons": price_consistency["valid_comparisons"],
            "price_changes": price_consistency["price_changes"],
            "price_consistency_pct": (
                None
                if pd.isna(price_consistency["price_consistency_pct"])
                else round(float(price_consistency["price_consistency_pct"]), 2)
            ),
        },
    )

    top_row = st.columns([1.2, 1.15, 1.35, 0.95, 1.05], gap="small")
    render_kpi_card(
        top_row[0],
        MAIN_FINANCE_KPI_COLUMNS[0],
        format_currency(kpis["Gross Spend"]),
        "before credits",
        finance=True,
        accent_class="finance-gross",
    )
    render_kpi_card(
        top_row[1],
        MAIN_FINANCE_KPI_COLUMNS[1],
        format_currency(kpis["Credits Received"]),
        "vendor gross credits",
        finance=True,
        accent_class="finance-credit",
    )
    render_kpi_card(
        top_row[2],
        MAIN_FINANCE_KPI_COLUMNS[2],
        format_currency(kpis["Effective Spend After Credits"]),
        "after credits",
        finance=True,
        accent_class="finance-effective",
    )
    render_kpi_card(
        top_row[3],
        "Unique Products",
        format_integer(kpis["Unique Products"]),
        "standardized SKUs",
        accent_class="kpi-accent-gold",
    )
    render_kpi_card(
        top_row[4],
        "Total Orders Placed",
        format_integer(kpis["Total Orders Placed"]),
        "unique invoices",
    )

    st.markdown("<div class='kpi-row-gap'></div>", unsafe_allow_html=True)

    second_row = st.columns([0.72, 0.72, 0.9, 1.5], gap="small")
    render_kpi_card(
        second_row[0],
        "Avg Order Value",
        format_currency(kpis["Avg Order Value"]),
        "gross per order",
        accent_class="compact-card",
    )
    render_kpi_card(
        second_row[1],
        "Order Frequency",
        format_order_frequency(kpis["Order Frequency"]),
        "orders per month",
        accent_class="compact-card",
    )
    render_kpi_card(
        second_row[2],
        "Price Consistency",
        format_percentage_or_na(kpis["Price Consistency"]),
        "stable unit pricing over time",
        accent_class="compact-card kpi-accent-success",
    )
    render_issue_overview_card(
        second_row[3],
        orders_with_issues=format_integer(kpis["Orders With Issues"]),
        issue_rate=format_percentage(kpis["Issue Rate"]),
    )

    monthly_spend_df = monthly_effective_spend_summary(procurement_events_df)
    monthly_credits_df = monthly_credits_summary(credits_df)
    monthly_orders_df = monthly_order_volume_summary(invoices_df)
    monthly_price_trend_df = monthly_price_change_trend_summary(procurement_events_df, max_products=6)
    top_products_spend_df = product_effective_spend_summary(procurement_events_df, top_n=5)
    product_analysis_df = product_analysis_summary(procurement_events_df)
    product_quantity_share_df = product_quantity_share_summary(procurement_events_df)

    print(
        "Monthly effective spend chart data:",
        monthly_spend_df.to_dict(orient="records"),
    )
    print(
        "Top products by effective spend chart data:",
        top_products_spend_df.to_dict(orient="records"),
    )
    print(
        "Monthly credits chart data:",
        monthly_credits_df.to_dict(orient="records"),
    )
    print(
        "Monthly orders chart data:",
        monthly_orders_df.to_dict(orient="records"),
    )
    print(
        "Price change trend chart data:",
        monthly_price_trend_df.to_dict(orient="records"),
    )
    print(
        "Product analysis table data:",
        product_analysis_df.to_dict(orient="records"),
    )
    print(
        "Product quantity share chart data:",
        {
            "total_ordered_qty": float(product_quantity_share_df["total_ordered_qty"].sum())
            if not product_quantity_share_df.empty
            else 0.0,
            "rows": product_quantity_share_df.to_dict(orient="records"),
        },
    )

    st.markdown("<div class='section-title'>Spend Analysis</div>", unsafe_allow_html=True)
    chart_columns = st.columns(2, gap="medium")

    with chart_columns[0]:
        monthly_effective_spend_card = st.container(border=True, height=VISUAL_CARD_HEIGHT)
        monthly_effective_spend_card.markdown(
            """
            <div class="panel-card-header-shell">
                <div class="chart-title">Monthly Effective Spend Trend</div>
                <div class="chart-subtitle">effective spend after credits by month</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if monthly_spend_df.empty:
            monthly_effective_spend_card.info("No monthly effective spend data available.")
        else:
            monthly_chart = build_monthly_effective_spend_chart(monthly_spend_df)
            monthly_effective_spend_card.plotly_chart(
                monthly_chart,
                use_container_width=True,
                config=PLOTLY_CHART_CONFIG,
            )

    with chart_columns[1]:
        top_products_effective_spend_card = st.container(border=True, height=VISUAL_CARD_HEIGHT)
        top_products_effective_spend_card.markdown(
            """
            <div class="panel-card-header-shell">
                <div class="chart-title">Top Products by Effective Spend</div>
                <div class="chart-subtitle">highest spend concentration by product</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if top_products_spend_df.empty:
            top_products_effective_spend_card.info("No product effective spend data available.")
        else:
            product_chart = build_top_products_effective_spend_chart(top_products_spend_df)
            top_products_effective_spend_card.plotly_chart(
                product_chart,
                use_container_width=True,
                config=PLOTLY_CHART_CONFIG,
            )

    st.markdown("<div class='product-analysis-gap'></div>", unsafe_allow_html=True)
    detail_columns = st.columns(2, gap="medium")

    with detail_columns[0]:
        st.markdown("<div class='product-analysis-title'>Product Analysis</div>", unsafe_allow_html=True)
        product_analysis_card = st.container(border=True, height=VISUAL_CARD_HEIGHT)
        render_product_analysis_table(product_analysis_card, product_analysis_df)
        st.markdown("<div class='product-analysis-gap'></div>", unsafe_allow_html=True)
        monthly_credits_card = st.container(border=True, height=VISUAL_CARD_HEIGHT)
        monthly_credits_card.markdown(
            """
            <div class="panel-card-header-shell">
                <div class="chart-title">Monthly Credits</div>
                <div class="chart-subtitle">monthly credits received over time</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if monthly_credits_df.empty:
            monthly_credits_card.info("No monthly credits data available.")
        else:
            monthly_credits_chart = build_monthly_credits_chart(monthly_credits_df)
            monthly_credits_card.plotly_chart(
                monthly_credits_chart,
                use_container_width=True,
                config=PLOTLY_CHART_CONFIG,
            )

    with detail_columns[1]:
        st.markdown(
            "<div class='product-analysis-title product-analysis-title-spacer'>Product Analysis</div>",
            unsafe_allow_html=True,
        )
        orders_per_month_card = st.container(border=True, height=VISUAL_CARD_HEIGHT)
        orders_per_month_card.markdown(
            """
            <div class="panel-card-header-shell">
                <div class="chart-title">Orders per Month</div>
                <div class="chart-subtitle">monthly order volume trend</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if monthly_orders_df.empty:
            orders_per_month_card.info("No monthly orders data available.")
        else:
            monthly_orders_chart = build_monthly_orders_chart(monthly_orders_df)
            orders_per_month_card.plotly_chart(
                monthly_orders_chart,
                use_container_width=True,
                config=PLOTLY_CHART_CONFIG,
            )
        st.markdown("<div class='product-analysis-gap'></div>", unsafe_allow_html=True)
        quantity_share_card = st.container(border=True, height=VISUAL_CARD_HEIGHT)
        quantity_share_card.markdown(
            """
            <div class="panel-card-header-shell">
                <div class="chart-title">Quantity ordered share by product</div>
                <div class="chart-subtitle">Share of total ordered quantity (kg) across all invoices</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if product_quantity_share_df.empty:
            quantity_share_card.info("No product quantity share data available.")
        else:
            quantity_share_columns = quantity_share_card.columns([0.48, 0.52], gap="small")
            quantity_share_chart = build_quantity_ordered_share_donut_chart(product_quantity_share_df)
            quantity_share_columns[0].plotly_chart(
                quantity_share_chart,
                use_container_width=True,
                config=PLOTLY_CHART_CONFIG,
            )
            render_quantity_share_summary_blocks(quantity_share_columns[1], product_quantity_share_df)

    st.markdown("<div class='product-analysis-gap'></div>", unsafe_allow_html=True)
    price_change_trend_card = st.container(border=True)
    price_change_trend_card.markdown(
        """
        <div class="panel-card-header-shell">
            <div class="chart-title">Price Change Trend</div>
            <div class="chart-subtitle">unit price movement over time</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if monthly_price_trend_df.empty:
        price_change_trend_card.info("No price trend data available.")
    else:
        price_change_chart = build_price_change_trend_chart(monthly_price_trend_df)
        price_change_trend_card.plotly_chart(
            price_change_chart,
            use_container_width=True,
            config=PLOTLY_CHART_CONFIG,
        )


if __name__ == "__main__":
    main()
