from __future__ import annotations

import numpy as np
import pandas as pd

from utils.data_model import PRICE_CONSISTENCY_TOLERANCE, build_month_dimension


MAIN_FINANCE_KPI_COLUMNS = [
    "Gross Spend",
    "Credits Received",
    "Effective Spend After Credits",
]

OPERATIONAL_KPI_COLUMNS = [
    "Unique Products",
    "Total Orders Placed",
    "Avg Order Value",
    "Order Frequency",
    "Price Consistency",
    "Orders With Issues",
    "Issue Rate",
]


def procurement_kpi_summary(
    invoices_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    products_df: pd.DataFrame,
    credits_df: pd.DataFrame,
    procurement_events_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    procurement_events_df = procurement_events_df if procurement_events_df is not None else pd.DataFrame()
    gross_spend = float(invoices_df["gross_total_eur"].sum()) if not invoices_df.empty else 0.0
    credits_received = float(_credit_recovered_series(credits_df).sum()) if not credits_df.empty else 0.0
    total_orders = int(invoices_df["invoice_no"].nunique()) if not invoices_df.empty else 0
    orders_with_issues = _orders_with_issues_count(orders_df)
    invoice_month_count = int(invoices_df["year_month"].dropna().nunique()) if not invoices_df.empty else 0
    price_consistency = price_consistency_analysis(procurement_events_df)

    return pd.DataFrame(
        [
            {
                "Unique Products": int(len(products_df)),
                "Total Orders Placed": total_orders,
                "Gross Spend": gross_spend,
                "Credits Received": credits_received,
                "Effective Spend After Credits": gross_spend - credits_received,
                "Avg Order Value": _safe_ratio(gross_spend, total_orders),
                "Order Frequency": _safe_ratio(total_orders, invoice_month_count),
                "Price Consistency": price_consistency["price_consistency_pct"],
                "Orders With Issues": orders_with_issues,
                "Issue Rate": _safe_ratio(orders_with_issues, total_orders, multiplier=100.0),
            }
        ],
        columns=[*OPERATIONAL_KPI_COLUMNS[:2], *MAIN_FINANCE_KPI_COLUMNS, *OPERATIONAL_KPI_COLUMNS[2:]],
    )


def main_finance_kpi_summary(
    invoices_df: pd.DataFrame,
    credits_df: pd.DataFrame,
) -> pd.DataFrame:
    gross_spend = float(invoices_df["gross_total_eur"].sum()) if not invoices_df.empty else 0.0
    credits_received = float(_credit_recovered_series(credits_df).sum()) if not credits_df.empty else 0.0
    return pd.DataFrame(
        [
            {
                "Gross Spend": gross_spend,
                "Credits Received": credits_received,
                "Effective Spend After Credits": gross_spend - credits_received,
            }
        ],
        columns=MAIN_FINANCE_KPI_COLUMNS,
    )


def monthly_orders_summary(
    invoices_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    credits_df: pd.DataFrame,
) -> pd.DataFrame:
    columns = [
        "year_month",
        "total_orders",
        "gross_spend",
        "net_spend",
        "credits_recovered",
        "effective_spend_after_credits",
        "average_order_value",
        "orders_with_issues",
    ]

    invoice_monthly = pd.DataFrame(columns=["year_month", "total_orders", "gross_spend", "net_spend"])
    if not invoices_df.empty:
        invoice_monthly = (
            invoices_df.groupby("year_month", dropna=False)
            .agg(
                total_orders=("invoice_no", "nunique"),
                gross_spend=("gross_total_eur", "sum"),
                net_spend=("net_total_eur", "sum"),
            )
            .reset_index()
        )

    credit_monthly = pd.DataFrame(columns=["year_month", "credits_recovered"])
    if not credits_df.empty:
        credits = credits_df.copy()
        credits["credits_recovered"] = _credit_recovered_series(credits)
        credit_monthly = (
            credits.groupby("year_month", dropna=False)
            .agg(credits_recovered=("credits_recovered", "sum"))
            .reset_index()
        )

    issue_monthly = pd.DataFrame(columns=["year_month", "orders_with_issues"])
    if not orders_df.empty:
        issue_monthly = (
            orders_df.loc[orders_df["issue_flag"]]
            .groupby("year_month", dropna=False)
            .agg(orders_with_issues=("invoice_no", "nunique"))
            .reset_index()
        )

    all_months = pd.concat(
        [
            invoice_monthly[["year_month"]] if not invoice_monthly.empty else pd.DataFrame(columns=["year_month"]),
            credit_monthly[["year_month"]] if not credit_monthly.empty else pd.DataFrame(columns=["year_month"]),
            issue_monthly[["year_month"]] if not issue_monthly.empty else pd.DataFrame(columns=["year_month"]),
        ],
        ignore_index=True,
    ).drop_duplicates()

    if all_months.empty:
        return pd.DataFrame(columns=columns)

    summary = all_months.merge(invoice_monthly, on="year_month", how="left")
    summary = summary.merge(credit_monthly, on="year_month", how="left")
    summary = summary.merge(issue_monthly, on="year_month", how="left")
    summary = summary.fillna(
        {
            "total_orders": 0,
            "gross_spend": 0.0,
            "net_spend": 0.0,
            "credits_recovered": 0.0,
            "orders_with_issues": 0,
        }
    )
    summary = summary.infer_objects(copy=False)
    summary["total_orders"] = summary["total_orders"].astype(int)
    summary["orders_with_issues"] = summary["orders_with_issues"].astype(int)
    summary["effective_spend_after_credits"] = summary["gross_spend"] - summary["credits_recovered"]
    summary["average_order_value"] = summary.apply(
        lambda row: _safe_ratio(row["gross_spend"], row["total_orders"]),
        axis=1,
    )
    return _sort_year_month(summary[columns])


def monthly_effective_spend_summary(procurement_events_df: pd.DataFrame | None) -> pd.DataFrame:
    columns = [
        "year_month",
        "year_month_label",
        "month_start_date",
        "effective_spend_after_credits",
    ]
    spend_events = _spend_ready_procurement_events(procurement_events_df)
    if spend_events.empty:
        return pd.DataFrame(columns=columns)

    summary = (
        spend_events.groupby("year_month", dropna=False)
        .agg(effective_spend_after_credits=("effective_line_total", "sum"))
        .reset_index()
    )
    month_dimension = build_month_dimension(year_month_keys=summary["year_month"])
    if month_dimension.empty:
        summary["year_month_label"] = summary["year_month"]
        summary["month_start_date"] = pd.to_datetime(summary["year_month"] + "-01", errors="coerce")
        return summary.sort_values("month_start_date", na_position="last").reset_index(drop=True)[columns]

    summary = summary.merge(
        month_dimension[["year_month_key", "year_month_label", "month_start_date"]],
        left_on="year_month",
        right_on="year_month_key",
        how="left",
    ).drop(columns=["year_month_key"], errors="ignore")
    return summary.sort_values("month_start_date", na_position="last").reset_index(drop=True)[columns]


def monthly_order_volume_summary(invoices_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "year_month",
        "year_month_label",
        "month_start_date",
        "total_orders",
    ]
    if invoices_df.empty:
        return pd.DataFrame(columns=columns)

    summary = (
        invoices_df.loc[invoices_df["invoice_no"].notna()]
        .groupby("year_month", dropna=False)
        .agg(total_orders=("invoice_no", "nunique"))
        .reset_index()
    )
    if summary.empty:
        return pd.DataFrame(columns=columns)

    month_dimension = build_month_dimension(year_month_keys=summary["year_month"])
    if month_dimension.empty:
        summary["year_month_label"] = summary["year_month"]
        summary["month_start_date"] = pd.to_datetime(summary["year_month"] + "-01", errors="coerce")
        return summary.sort_values("month_start_date", na_position="last").reset_index(drop=True)[columns]

    summary = summary.merge(
        month_dimension[["year_month_key", "year_month_label", "month_start_date"]],
        left_on="year_month",
        right_on="year_month_key",
        how="left",
    ).drop(columns=["year_month_key"], errors="ignore")
    return summary.sort_values("month_start_date", na_position="last").reset_index(drop=True)[columns]


def monthly_credits_summary(credits_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "year_month",
        "year_month_label",
        "month_start_date",
        "credits_received",
    ]
    if credits_df.empty:
        return pd.DataFrame(columns=columns)

    credits = credits_df.copy()
    credits["credits_received"] = _credit_recovered_series(credits)
    summary = (
        credits.loc[credits["year_month"].notna()]
        .groupby("year_month", dropna=False)
        .agg(credits_received=("credits_received", "sum"))
        .reset_index()
    )
    if summary.empty:
        return pd.DataFrame(columns=columns)

    month_dimension = build_month_dimension(year_month_keys=summary["year_month"])
    if month_dimension.empty:
        summary["year_month_label"] = summary["year_month"]
        summary["month_start_date"] = pd.to_datetime(summary["year_month"] + "-01", errors="coerce")
        return summary.sort_values("month_start_date", na_position="last").reset_index(drop=True)[columns]

    summary = summary.merge(
        month_dimension[["year_month_key", "year_month_label", "month_start_date"]],
        left_on="year_month",
        right_on="year_month_key",
        how="left",
    ).drop(columns=["year_month_key"], errors="ignore")
    return summary.sort_values("month_start_date", na_position="last").reset_index(drop=True)[columns]


def monthly_price_change_trend_summary(
    procurement_events_df: pd.DataFrame | None,
    *,
    max_products: int | None = None,
) -> pd.DataFrame:
    columns = [
        "product_standard_name",
        "year_month",
        "year_month_label",
        "month_start_date",
        "plotted_unit_price",
        "price_event_count",
    ]
    price_events = build_clean_price_events(procurement_events_df)
    if price_events.empty:
        return pd.DataFrame(columns=columns)

    valid_events = price_events.loc[
        price_events["include_in_price_consistency"]
        & price_events["standardized_product"].notna()
        & price_events["effective_event_date"].notna()
        & price_events["final_price_for_consistency"].notna()
        & (price_events["final_price_for_consistency"] > 0)
    ].copy()
    if valid_events.empty:
        return pd.DataFrame(columns=columns)

    valid_events["year_month"] = pd.to_datetime(
        valid_events["effective_event_date"], errors="coerce"
    ).dt.to_period("M").astype("string")
    valid_events = valid_events.loc[valid_events["year_month"].notna()].copy()
    if valid_events.empty:
        return pd.DataFrame(columns=columns)

    monthly_summary = (
        valid_events.groupby(["standardized_product", "year_month"], dropna=False)
        .agg(
            plotted_unit_price=("final_price_for_consistency", "mean"),
            price_event_count=("invoice_no", "size"),
        )
        .reset_index()
        .rename(columns={"standardized_product": "product_standard_name"})
    )
    if monthly_summary.empty:
        return pd.DataFrame(columns=columns)

    if max_products is not None and max_products > 0:
        ranked_products = (
            monthly_summary.groupby("product_standard_name", dropna=False)
            .agg(
                month_count=("year_month", "nunique"),
                total_events=("price_event_count", "sum"),
            )
            .reset_index()
            .sort_values(
                ["month_count", "total_events", "product_standard_name"],
                ascending=[False, False, True],
                na_position="last",
            )
        )
        keep_products = ranked_products.head(max_products)["product_standard_name"]
        monthly_summary = monthly_summary.loc[
            monthly_summary["product_standard_name"].isin(keep_products)
        ].copy()

    month_dimension = build_month_dimension(year_month_keys=monthly_summary["year_month"])
    if month_dimension.empty:
        monthly_summary["year_month_label"] = monthly_summary["year_month"]
        monthly_summary["month_start_date"] = pd.to_datetime(
            monthly_summary["year_month"] + "-01", errors="coerce"
        )
    else:
        monthly_summary = monthly_summary.merge(
            month_dimension[["year_month_key", "year_month_label", "month_start_date"]],
            left_on="year_month",
            right_on="year_month_key",
            how="left",
        ).drop(columns=["year_month_key"], errors="ignore")

    return monthly_summary.sort_values(
        ["month_start_date", "product_standard_name"],
        ascending=[True, True],
        na_position="last",
    ).reset_index(drop=True)[columns]


def product_effective_spend_summary(
    procurement_events_df: pd.DataFrame | None,
    *,
    top_n: int | None = None,
) -> pd.DataFrame:
    columns = [
        "product_standard_name",
        "gross_spend",
        "credits_received",
        "effective_spend_after_credits",
    ]
    spend_events = _spend_ready_procurement_events(procurement_events_df)
    if spend_events.empty:
        return pd.DataFrame(columns=columns)
    spend_events = spend_events.loc[spend_events["standardized_product"].notna()].copy()
    if spend_events.empty:
        return pd.DataFrame(columns=columns)

    summary = (
        spend_events.groupby("standardized_product", dropna=False)
        .agg(
            gross_spend=("invoice_line_total", "sum"),
            effective_spend_after_credits=("effective_line_total", "sum"),
        )
        .reset_index()
        .rename(columns={"standardized_product": "product_standard_name"})
    )
    summary["credits_received"] = summary["gross_spend"] - summary["effective_spend_after_credits"]
    summary = summary.sort_values(
        ["effective_spend_after_credits", "product_standard_name"],
        ascending=[False, True],
        na_position="last",
    ).reset_index(drop=True)

    if top_n is not None and top_n > 0:
        summary = summary.head(top_n).reset_index(drop=True)

    return summary[columns]


def product_analysis_summary(procurement_events_df: pd.DataFrame | None) -> pd.DataFrame:
    columns = [
        "product_standard_name",
        "quantity_ordered",
        "quantity_received",
        "orders_containing",
        "ordering_frequency_pct",
        "total_orders_in_scope",
    ]
    if procurement_events_df is None or procurement_events_df.empty:
        return pd.DataFrame(columns=columns)

    products = procurement_events_df.loc[
        procurement_events_df["invoice_no"].notna() & procurement_events_df["standardized_product"].notna()
    ].copy()
    if products.empty:
        return pd.DataFrame(columns=columns)

    ordered_qty_field = "ordered_qty" if "ordered_qty" in products.columns else "invoice_qty"
    if ordered_qty_field not in products.columns:
        raise ValueError(
            "product_analysis_summary requires an ordered quantity field. "
            f"Expected 'ordered_qty' or 'invoice_qty', received columns: {list(products.columns)}"
        )

    products["quantity_ordered_for_summary"] = products[ordered_qty_field].fillna(products["invoice_qty"]).fillna(0.0)
    products["quantity_received_for_summary"] = products["effective_qty"].fillna(products["invoice_qty"]).fillna(0.0)

    total_orders_in_scope = int(products["invoice_no"].dropna().nunique())
    if total_orders_in_scope == 0:
        return pd.DataFrame(columns=columns)

    summary = (
        products.groupby("standardized_product", dropna=False)
        .agg(
            quantity_ordered=("quantity_ordered_for_summary", "sum"),
            quantity_received=("quantity_received_for_summary", "sum"),
            orders_containing=("invoice_no", "nunique"),
        )
        .reset_index()
        .rename(columns={"standardized_product": "product_standard_name"})
    )
    summary["ordering_frequency_pct"] = summary["orders_containing"].apply(
        lambda value: _safe_ratio(value, total_orders_in_scope, multiplier=100.0)
    )
    summary["total_orders_in_scope"] = total_orders_in_scope
    summary = summary.sort_values(
        ["quantity_ordered", "orders_containing", "product_standard_name"],
        ascending=[False, False, True],
        na_position="last",
    ).reset_index(drop=True)
    return summary[columns]


def product_quantity_share_summary(procurement_events_df: pd.DataFrame | None) -> pd.DataFrame:
    columns = [
        "product_standard_name",
        "total_ordered_qty",
        "quantity_share_pct",
    ]
    product_summary = product_analysis_summary(procurement_events_df)
    if product_summary.empty:
        return pd.DataFrame(columns=columns)

    total_ordered_qty = float(product_summary["quantity_ordered"].sum())
    if total_ordered_qty <= 0:
        return pd.DataFrame(columns=columns)

    summary = product_summary.rename(columns={"quantity_ordered": "total_ordered_qty"}).copy()
    summary["quantity_share_pct"] = summary["total_ordered_qty"].apply(
        lambda value: _safe_ratio(value, total_ordered_qty, multiplier=100.0)
    )
    return summary[columns].reset_index(drop=True)


def issue_summary(orders_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "issue_type",
        "issue_count",
        "issue_percentage",
        "affected_orders_count",
        "affected_orders_percentage",
    ]
    if orders_df.empty:
        return pd.DataFrame(columns=columns)

    issue_rows = orders_df.loc[orders_df["issue_flag"]].copy()
    if issue_rows.empty:
        return pd.DataFrame(columns=columns)

    total_issue_count = len(issue_rows)
    total_orders = int(orders_df["invoice_no"].nunique())
    summary = (
        issue_rows.groupby("issue_type", dropna=False)
        .agg(
            issue_count=("order_line_id", "size"),
            affected_orders_count=("invoice_no", "nunique"),
        )
        .reset_index()
    )
    summary["issue_percentage"] = summary["issue_count"].apply(
        lambda value: _safe_ratio(value, total_issue_count, multiplier=100.0)
    )
    summary["affected_orders_percentage"] = summary["affected_orders_count"].apply(
        lambda value: _safe_ratio(value, total_orders, multiplier=100.0)
    )
    return summary[columns].sort_values(
        ["issue_count", "affected_orders_count", "issue_type"],
        ascending=[False, False, True],
        na_position="last",
    ).reset_index(drop=True)


def product_frequency_summary(orders_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "product_standard_name",
        "order_frequency",
        "total_qty_ordered",
        "total_qty_invoiced",
        "total_qty_difference",
        "issue_count",
        "issue_percentage_within_product",
    ]
    products = _orders_with_product_name(orders_df)
    if products.empty:
        return pd.DataFrame(columns=columns)

    summary = (
        products.groupby("product_standard_name", dropna=False)
        .agg(
            order_frequency=("order_line_id", "size"),
            total_qty_ordered=("qty_ordered_kg", "sum"),
            total_qty_invoiced=("qty_invoiced_kg", "sum"),
            total_qty_difference=("qty_difference_kg", "sum"),
            issue_count=("issue_flag", "sum"),
        )
        .reset_index()
    )
    summary["issue_count"] = summary["issue_count"].astype(int)
    summary["issue_percentage_within_product"] = summary.apply(
        lambda row: _safe_ratio(row["issue_count"], row["order_frequency"], multiplier=100.0),
        axis=1,
    )
    return summary[columns].sort_values(
        ["order_frequency", "product_standard_name"],
        ascending=[False, True],
    ).reset_index(drop=True)


def product_price_trend_summary(orders_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "product_standard_name",
        "year_month",
        "average_unit_price",
        "min_unit_price",
        "max_unit_price",
        "previous_price",
        "price_change",
        "price_change_percentage",
    ]
    products = _orders_with_product_name(orders_df)
    if products.empty:
        return pd.DataFrame(columns=columns)

    valid_prices = products.loc[
        products["year_month"].notna() & products["unit_price_eur"].notna()
    ].copy()
    if valid_prices.empty:
        return pd.DataFrame(columns=columns)

    summary = (
        valid_prices.groupby(["product_standard_name", "year_month"], dropna=False)
        .agg(
            average_unit_price=("unit_price_eur", "mean"),
            min_unit_price=("unit_price_eur", "min"),
            max_unit_price=("unit_price_eur", "max"),
        )
        .reset_index()
    )
    summary["_year_month_sort"] = pd.to_datetime(summary["year_month"] + "-01", errors="coerce")
    summary = summary.sort_values(
        ["product_standard_name", "_year_month_sort"],
        ascending=[True, True],
        na_position="last",
    ).reset_index(drop=True)
    summary["previous_price"] = summary.groupby("product_standard_name")["average_unit_price"].shift(1)
    summary["price_change"] = summary["average_unit_price"] - summary["previous_price"]
    summary["price_change_percentage"] = np.where(
        summary["previous_price"].notna() & (summary["previous_price"] != 0),
        (summary["price_change"] / summary["previous_price"]) * 100.0,
        np.nan,
    )
    return summary[columns].reset_index(drop=True)


def credit_summary(credits_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "year_month",
        "product_credited_standard",
        "credit_count",
        "credited_qty",
        "credited_net_total",
        "credited_gross_total",
        "full_credit_count",
        "partial_credit_count",
    ]
    if credits_df.empty:
        return pd.DataFrame(columns=columns)

    credits = credits_df.copy()
    credits["credited_gross_total"] = _credit_recovered_series(credits)
    credits["credit_type_normalized"] = credits["credit_type"].astype("string").str.strip().str.casefold()
    summary = (
        credits.groupby(["year_month", "product_credited_standard"], dropna=False)
        .agg(
            credit_count=("credit_note_no", "size"),
            credited_qty=("qty_credited_kg", "sum"),
            credited_net_total=("credit_line_total_eur", "sum"),
            credited_gross_total=("credited_gross_total", "sum"),
            full_credit_count=("credit_type_normalized", lambda values: int((values == "full").sum())),
            partial_credit_count=("credit_type_normalized", lambda values: int((values == "partial").sum())),
        )
        .reset_index()
    )
    return _sort_year_month(summary[columns], secondary_sort=["product_credited_standard"])


def build_clean_price_events(procurement_events_df: pd.DataFrame | None) -> pd.DataFrame:
    columns = [
        "invoice_no",
        "vendor_name",
        "vendor_key",
        "standardized_product",
        "effective_event_date",
        "invoice_unit_price",
        "gu_matched",
        "gu_type",
        "gu_credit_note_no",
        "gu_credit_date",
        "gu_credit_type_raw",
        "correction_reason",
        "credited_qty",
        "has_trustworthy_replacement_price",
        "final_price_for_consistency",
        "include_in_price_consistency",
    ]
    if procurement_events_df is None or procurement_events_df.empty:
        return pd.DataFrame(columns=columns)

    price_events = procurement_events_df.copy()
    price_events["final_price_for_consistency"] = price_events["effective_unit_price"]
    return price_events[columns].sort_values(
        ["vendor_name", "standardized_product", "effective_event_date", "invoice_no"],
        na_position="last",
    ).reset_index(drop=True)


def price_consistency_analysis(
    procurement_events_df: pd.DataFrame | None,
    *,
    tolerance: float = PRICE_CONSISTENCY_TOLERANCE,
) -> dict[str, object]:
    price_events = build_clean_price_events(procurement_events_df)
    if price_events.empty:
        return {
            "price_events_df": price_events,
            "kept_invoice_price_events": 0,
            "replaced_price_events": 0,
            "excluded_ambiguous_gu_events": 0,
            "total_cleaned_price_events": 0,
            "valid_comparisons": 0,
            "price_changes": 0,
            "price_consistency_pct": np.nan,
        }

    included_events = price_events.loc[
        price_events["include_in_price_consistency"]
        & price_events["effective_event_date"].notna()
        & price_events["final_price_for_consistency"].notna()
        & (price_events["final_price_for_consistency"] > 0)
    ].copy()

    kept_invoice_price_events = int(
        price_events["gu_type"].isin(["no_gu_match", "quantity_correction_only"]).sum()
    )
    replaced_price_events = int((price_events["gu_type"] == "trustworthy_price_correction").sum())
    excluded_ambiguous_gu_events = int((price_events["gu_type"] == "ambiguous_gu_adjustment").sum())

    if included_events.empty:
        return {
            "price_events_df": included_events,
            "kept_invoice_price_events": kept_invoice_price_events,
            "replaced_price_events": replaced_price_events,
            "excluded_ambiguous_gu_events": excluded_ambiguous_gu_events,
            "total_cleaned_price_events": 0,
            "valid_comparisons": 0,
            "price_changes": 0,
            "price_consistency_pct": np.nan,
        }

    included_events = included_events.sort_values(
        ["vendor_key", "standardized_product", "effective_event_date", "invoice_no"],
        na_position="last",
    ).reset_index(drop=True)
    included_events["previous_final_price"] = included_events.groupby(
        ["vendor_key", "standardized_product"],
        dropna=False,
    )["final_price_for_consistency"].shift(1)
    included_events["valid_comparison"] = included_events["previous_final_price"].notna()
    included_events["price_change"] = included_events.apply(
        lambda row: _price_changed(
            row["final_price_for_consistency"],
            row["previous_final_price"],
            tolerance=tolerance,
        )
        if row["valid_comparison"]
        else False,
        axis=1,
    )

    valid_comparisons = int(included_events["valid_comparison"].sum())
    price_changes = int(included_events["price_change"].sum())
    price_consistency_pct = (
        np.nan
        if valid_comparisons == 0
        else ((valid_comparisons - price_changes) / valid_comparisons) * 100.0
    )
    return {
        "price_events_df": included_events,
        "kept_invoice_price_events": kept_invoice_price_events,
        "replaced_price_events": replaced_price_events,
        "excluded_ambiguous_gu_events": excluded_ambiguous_gu_events,
        "total_cleaned_price_events": int(len(included_events)),
        "valid_comparisons": valid_comparisons,
        "price_changes": price_changes,
        "price_consistency_pct": price_consistency_pct,
    }


def _orders_with_issues_count(orders_df: pd.DataFrame) -> int:
    if orders_df.empty:
        return 0
    return int(orders_df.loc[orders_df["issue_flag"], "invoice_no"].dropna().nunique())


def _orders_with_product_name(orders_df: pd.DataFrame) -> pd.DataFrame:
    if orders_df.empty:
        return pd.DataFrame()
    products = orders_df.copy()
    products["product_standard_name"] = products[
        ["product_invoiced_standard", "product_ordered_standard"]
    ].bfill(axis=1).iloc[:, 0]
    return products.loc[products["product_standard_name"].notna()].copy()


def _credit_recovered_series(credits_df: pd.DataFrame) -> pd.Series:
    if credits_df.empty:
        return pd.Series(dtype=float)
    return credits_df["credit_gross_total_eur"].fillna(0.0)


def _spend_ready_procurement_events(procurement_events_df: pd.DataFrame | None) -> pd.DataFrame:
    if procurement_events_df is None or procurement_events_df.empty:
        return pd.DataFrame(
            columns=["year_month", "standardized_product", "invoice_line_total", "effective_line_total"]
        )
    spend_events = procurement_events_df.loc[
        procurement_events_df["include_in_spend"]
        & procurement_events_df["effective_line_total"].notna()
    ].copy()
    return spend_events


def _price_changed(current_price: float, previous_price: float, *, tolerance: float) -> bool:
    if pd.isna(current_price) or pd.isna(previous_price) or float(previous_price) == 0:
        return False
    return abs(float(current_price) - float(previous_price)) / abs(float(previous_price)) > tolerance


def _safe_ratio(numerator: float | int, denominator: float | int, *, multiplier: float = 1.0) -> float:
    if denominator in (0, 0.0) or pd.isna(denominator):
        return 0.0
    return float(numerator) / float(denominator) * multiplier


def _sort_year_month(df: pd.DataFrame, secondary_sort: list[str] | None = None) -> pd.DataFrame:
    if df.empty:
        return df
    secondary_sort = secondary_sort or []
    sorted_df = df.copy()
    sorted_df["_year_month_sort"] = pd.to_datetime(sorted_df["year_month"] + "-01", errors="coerce")
    sorted_df = sorted_df.sort_values(
        ["_year_month_sort", *secondary_sort],
        ascending=[True, *([True] * len(secondary_sort))],
        na_position="last",
    )
    return sorted_df.drop(columns="_year_month_sort").reset_index(drop=True)


def build_issue_summary(orders_df: pd.DataFrame) -> pd.DataFrame:
    summary = issue_summary(orders_df)
    if summary.empty:
        return pd.DataFrame(
            columns=[
                "issue_type",
                "line_count",
                "invoice_count",
                "qty_difference_kg",
                "line_total_eur",
                "extra_charged_net_line",
                "extra_charged_gross_line",
            ]
        )

    issue_rows = orders_df.loc[orders_df["issue_flag"]].copy()
    extras = (
        issue_rows.groupby("issue_type", dropna=False)
        .agg(
            qty_difference_kg=("qty_difference_kg", "sum"),
            line_total_eur=("line_total_eur", "sum"),
            extra_charged_net_line=("extra_charged_net_line", "sum"),
            extra_charged_gross_line=("extra_charged_gross_line", "sum"),
        )
        .reset_index()
    )
    merged = summary.merge(extras, on="issue_type", how="left")
    merged = merged.rename(
        columns={
            "issue_count": "line_count",
            "affected_orders_count": "invoice_count",
        }
    )
    return merged[
        [
            "issue_type",
            "line_count",
            "invoice_count",
            "qty_difference_kg",
            "line_total_eur",
            "extra_charged_net_line",
            "extra_charged_gross_line",
        ]
    ]


def build_product_frequency_summary(orders_df: pd.DataFrame) -> pd.DataFrame:
    summary = product_frequency_summary(orders_df)
    if summary.empty:
        return pd.DataFrame(
            columns=[
                "product_standard_name",
                "order_line_count",
                "invoice_count",
                "qty_ordered_kg",
                "qty_invoiced_kg",
                "line_total_eur",
                "avg_unit_price_eur",
            ]
        )

    products = _orders_with_product_name(orders_df)
    extras = (
        products.groupby("product_standard_name", dropna=False)
        .agg(
            invoice_count=("invoice_no", "nunique"),
            line_total_eur=("line_total_eur", "sum"),
            avg_unit_price_eur=("unit_price_eur", "mean"),
        )
        .reset_index()
    )
    merged = summary.merge(extras, on="product_standard_name", how="left")
    merged = merged.rename(
        columns={
            "order_frequency": "order_line_count",
            "total_qty_ordered": "qty_ordered_kg",
            "total_qty_invoiced": "qty_invoiced_kg",
        }
    )
    return merged[
        [
            "product_standard_name",
            "order_line_count",
            "invoice_count",
            "qty_ordered_kg",
            "qty_invoiced_kg",
            "line_total_eur",
            "avg_unit_price_eur",
        ]
    ]


def build_product_price_trend_summary(orders_df: pd.DataFrame) -> pd.DataFrame:
    summary = product_price_trend_summary(orders_df)
    if summary.empty:
        return pd.DataFrame(
            columns=[
                "year_month",
                "product_standard_name",
                "order_line_count",
                "avg_unit_price_eur",
                "min_unit_price_eur",
                "max_unit_price_eur",
            ]
        )

    products = _orders_with_product_name(orders_df)
    order_counts = (
        products.groupby(["product_standard_name", "year_month"], dropna=False)
        .agg(order_line_count=("order_line_id", "size"))
        .reset_index()
    )
    merged = summary.merge(order_counts, on=["product_standard_name", "year_month"], how="left")
    merged = merged.rename(
        columns={
            "average_unit_price": "avg_unit_price_eur",
            "min_unit_price": "min_unit_price_eur",
            "max_unit_price": "max_unit_price_eur",
        }
    )
    return merged[
        [
            "year_month",
            "product_standard_name",
            "order_line_count",
            "avg_unit_price_eur",
            "min_unit_price_eur",
            "max_unit_price_eur",
        ]
    ]


def build_credit_summary(credits_df: pd.DataFrame, by_period: bool = True) -> pd.DataFrame:
    summary = credit_summary(credits_df)
    if summary.empty:
        if by_period:
            return pd.DataFrame(
                columns=[
                    "year_month",
                    "credit_note_count",
                    "credit_line_count",
                    "reference_invoice_count",
                    "qty_credited_kg",
                    "credit_line_total_eur",
                    "credit_vat_eur",
                    "credit_gross_total_eur",
                ]
            )
        return pd.DataFrame(
            columns=[
                "credit_note_count",
                "credit_line_count",
                "reference_invoice_count",
                "qty_credited_kg",
                "credit_line_total_eur",
                "credit_vat_eur",
                "credit_gross_total_eur",
            ]
        )

    if by_period:
        credits = credits_df.copy()
        credits["credited_gross_total"] = _credit_recovered_series(credits)
        return (
            credits.groupby("year_month", dropna=False)
            .agg(
                credit_note_count=("credit_note_no", "nunique"),
                credit_line_count=("credit_note_no", "size"),
                reference_invoice_count=("reference_invoice_no", "nunique"),
                qty_credited_kg=("qty_credited_kg", "sum"),
                credit_line_total_eur=("credit_line_total_eur", "sum"),
                credit_vat_eur=("credit_vat_eur", "sum"),
                credit_gross_total_eur=("credited_gross_total", "sum"),
            )
            .reset_index()
            .pipe(_sort_year_month)
        )

    return pd.DataFrame(
        [
            {
                "credit_note_count": credits_df["credit_note_no"].nunique(),
                "credit_line_count": len(credits_df),
                "reference_invoice_count": credits_df["reference_invoice_no"].nunique(),
                "qty_credited_kg": credits_df["qty_credited_kg"].sum(),
                "credit_line_total_eur": credits_df["credit_line_total_eur"].sum(),
                "credit_vat_eur": credits_df["credit_vat_eur"].sum(),
                "credit_gross_total_eur": _credit_recovered_series(credits_df).sum(),
            }
        ]
    )


def build_spend_summary(invoices_df: pd.DataFrame, by_period: bool = True) -> pd.DataFrame:
    if invoices_df.empty:
        if by_period:
            return pd.DataFrame(
                columns=[
                    "year_month",
                    "invoice_count",
                    "vendor_count",
                    "line_count",
                    "net_total_eur",
                    "vat_total_eur",
                    "gross_total_eur",
                    "extra_charged_net_total",
                    "extra_charged_gross_total",
                ]
            )
        return pd.DataFrame(
            columns=[
                "invoice_count",
                "vendor_count",
                "line_count",
                "net_total_eur",
                "vat_total_eur",
                "gross_total_eur",
                "extra_charged_net_total",
                "extra_charged_gross_total",
            ]
        )

    if by_period:
        return (
            invoices_df.groupby("year_month", dropna=False)
            .agg(
                invoice_count=("invoice_no", "nunique"),
                vendor_count=("vendor_name", "nunique"),
                line_count=("line_count", "sum"),
                net_total_eur=("net_total_eur", "sum"),
                vat_total_eur=("vat_total_eur", "sum"),
                gross_total_eur=("gross_total_eur", "sum"),
                extra_charged_net_total=("extra_charged_net_total", "sum"),
                extra_charged_gross_total=("extra_charged_gross_total", "sum"),
            )
            .reset_index()
            .pipe(_sort_year_month)
        )

    return pd.DataFrame(
        [
            {
                "invoice_count": invoices_df["invoice_no"].nunique(),
                "vendor_count": invoices_df["vendor_name"].nunique(),
                "line_count": invoices_df["line_count"].sum(),
                "net_total_eur": invoices_df["net_total_eur"].sum(),
                "vat_total_eur": invoices_df["vat_total_eur"].sum(),
                "gross_total_eur": invoices_df["gross_total_eur"].sum(),
                "extra_charged_net_total": invoices_df["extra_charged_net_total"].sum(),
                "extra_charged_gross_total": invoices_df["extra_charged_gross_total"].sum(),
            }
        ]
    )


def build_monthly_orders_summary(orders_df: pd.DataFrame) -> pd.DataFrame:
    if orders_df.empty:
        return pd.DataFrame(
            columns=[
                "year_month",
                "order_line_count",
                "invoice_count",
                "vendor_count",
                "qty_ordered_kg",
                "qty_invoiced_kg",
                "qty_difference_kg",
                "line_total_eur",
                "extra_charged_net_line",
                "extra_charged_gross_line",
            ]
        )

    return (
        orders_df.groupby("year_month", dropna=False)
        .agg(
            order_line_count=("order_line_id", "size"),
            invoice_count=("invoice_no", "nunique"),
            vendor_count=("vendor_name", "nunique"),
            qty_ordered_kg=("qty_ordered_kg", "sum"),
            qty_invoiced_kg=("qty_invoiced_kg", "sum"),
            qty_difference_kg=("qty_difference_kg", "sum"),
            line_total_eur=("line_total_eur", "sum"),
            extra_charged_net_line=("extra_charged_net_line", "sum"),
            extra_charged_gross_line=("extra_charged_gross_line", "sum"),
        )
        .reset_index()
        .pipe(_sort_year_month)
    )
