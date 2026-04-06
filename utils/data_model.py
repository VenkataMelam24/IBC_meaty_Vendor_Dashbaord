from __future__ import annotations

import re
from typing import Sequence

import numpy as np
import pandas as pd

from utils.data_loader import normalize_column_names
from utils.product_mapper import PRODUCT_MASTER, standardize_product_name


PERIOD_COLUMNS = ["year", "month_number", "month_name", "year_month"]
PRICE_CONSISTENCY_TOLERANCE = 0.01

DATE_DIMENSION_COLUMNS = [
    "date",
    "year",
    "month_number",
    "month_name",
    "month_short",
    "year_month_key",
    "year_month_label",
    "month_start_date",
    "quarter",
    "year_quarter_label",
]

MONTH_DIMENSION_COLUMNS = [
    "year",
    "month_number",
    "month_name",
    "month_short",
    "year_month_key",
    "year_month_label",
    "month_start_date",
    "quarter",
    "year_quarter_label",
]

INVOICE_COLUMNS = [
    "invoice_no",
    "invoice_date",
    "delivery_date",
    "due_date",
    "order_date",
    "requested_delivery_date",
    "vendor_name",
    "vendor_email",
    "ordered_by",
    "net_total_eur",
    "vat_total_eur",
    "gross_total_eur",
    "extra_charged_net_total",
    "extra_charged_gross_total",
    "line_count",
    *PERIOD_COLUMNS,
]

ORDER_COLUMNS = [
    "order_line_id",
    "invoice_no",
    "order_date",
    "order_sent_time",
    "requested_delivery_date",
    "vendor_name",
    "ordered_by",
    "product_ordered_raw",
    "product_invoiced_raw",
    "product_ordered_standard",
    "product_invoiced_standard",
    "qty_ordered_kg",
    "qty_invoiced_kg",
    "qty_difference_kg",
    "unit_price_eur",
    "line_total_eur",
    "tally_status_raw",
    "issue_type",
    "issue_flag",
    "extra_charged_net_line",
    "extra_charged_gross_line",
    "invoice_date",
    "delivery_date",
    "due_date",
    *PERIOD_COLUMNS,
]

PRODUCT_COLUMNS = [
    "product_id",
    "product_standard_name",
    "product_category",
    "unit",
    "active_flag",
]

CREDIT_COLUMNS = [
    "credit_note_no",
    "credit_date",
    "reference_invoice_no",
    "related_invoice_date",
    "vendor_name",
    "product_credited_raw",
    "product_credited_standard",
    "qty_credited_kg",
    "credit_unit_price_eur",
    "credit_line_total_eur",
    "credit_vat_eur",
    "credit_gross_total_eur",
    "original_invoice_qty_kg",
    "original_invoice_unit_price_eur",
    "effective_qty_after_credit_kg",
    "credit_type",
    "reason_notes",
    *PERIOD_COLUMNS,
]

PROCUREMENT_EVENT_COLUMNS = [
    "invoice_no",
    "invoice_date",
    "effective_event_date",
    "vendor_name",
    "vendor_key",
    "standardized_product",
    "ordered_qty",
    "invoice_qty",
    "invoice_unit_price",
    "invoice_line_total",
    "invoice_line_total_net",
    "gu_matched",
    "gu_type",
    "gu_credit_note_no",
    "gu_credit_date",
    "gu_credit_type_raw",
    "credited_qty",
    "credited_amount",
    "credited_amount_net",
    "effective_qty",
    "effective_line_total",
    "effective_line_total_net",
    "effective_unit_price",
    "include_in_spend",
    "include_in_price_consistency",
    "include_in_issue_metrics",
    "has_trustworthy_replacement_price",
    "issue_flag",
    "issue_type",
    "correction_reason",
    "modeling_note",
    *PERIOD_COLUMNS,
]


ORDER_FIELD_ALIASES = {
    "order_line_id": ["order_line_id", "line_id", "position_no", "order_position_id"],
    "invoice_no": ["invoice_no", "invoice_number", "rechnung_nr", "rechnungsnummer"],
    "invoice_date": ["invoice_date", "rechnungsdatum"],
    "delivery_date": ["delivery_date", "lieferdatum"],
    "due_date": ["due_date", "faelligkeitsdatum", "payment_due_date"],
    "order_date": ["order_date", "bestelldatum"],
    "requested_delivery_date": [
        "requested_delivery_date",
        "requested_delivery",
        "wunschlieferdatum",
    ],
    "vendor_name": ["vendor_name", "supplier_name", "vendor", "lieferant"],
    "vendor_email": ["vendor_email", "supplier_email", "lieferant_email"],
    "ordered_by": ["ordered_by", "bestellt_von", "purchased_by"],
    "order_sent_time": ["order_sent_time", "bestellzeit", "sent_time"],
    "product_ordered_raw": [
        "product_ordered_raw",
        "product_ordered",
        "ordered_product",
        "bestellartikel",
    ],
    "product_invoiced_raw": [
        "product_invoiced_raw",
        "product_invoiced",
        "invoiced_product",
        "rechnungsartikel",
    ],
    "qty_ordered_kg": [
        "qty_ordered_kg",
        "ordered_qty_kg",
        "quantity_ordered_kg",
        "bestellmenge_kg",
        "menge_bestellt_kg",
        "qty_ordered",
    ],
    "qty_invoiced_kg": [
        "qty_invoiced_kg",
        "invoiced_qty_kg",
        "quantity_invoiced_kg",
        "rechnungsmenge_kg",
        "menge_berechnet_kg",
        "qty_invoiced",
    ],
    "unit_price_eur": [
        "unit_price_eur",
        "price_per_kg_eur",
        "einzelpreis_eur",
        "unit_price",
    ],
    "line_total_eur": [
        "line_total_eur",
        "line_net_total_eur",
        "line_total",
        "positionswert_eur",
        "line_amount_eur",
    ],
    "tally_status_raw": ["tally_status_raw", "tally_status", "abgleich_status", "status"],
    "net_total_eur": [
        "net_total_eur",
        "invoice_net_total_eur",
        "net_total",
        "nettobetrag",
        "net_amount_eur",
    ],
    "vat_total_eur": [
        "vat_total_eur",
        "invoice_vat_total_eur",
        "vat_total",
        "vat",
        "mwst_betrag",
        "tax_total_eur",
    ],
    "gross_total_eur": [
        "gross_total_eur",
        "invoice_gross_total_eur",
        "gross_total",
        "bruttobetrag",
        "gross_amount_eur",
    ],
    "extra_charged_net_total": [
        "extra_charged_net_total",
        "invoice_extra_net_total",
        "extra_net_total_eur",
        "extra_charged_net",
        "nachbelastung_netto",
    ],
    "extra_charged_gross_total": [
        "extra_charged_gross_total",
        "invoice_extra_gross_total",
        "extra_gross_total_eur",
        "extra_charged_gross",
        "nachbelastung_brutto",
    ],
    "extra_charged_net_line": [
        "extra_charged_net_line",
        "extra_net_line_eur",
        "overcharge_net_line",
        "nachbelastung_netto_zeile",
    ],
    "extra_charged_gross_line": [
        "extra_charged_gross_line",
        "extra_gross_line_eur",
        "overcharge_gross_line",
        "nachbelastung_brutto_zeile",
    ],
}


CREDIT_FIELD_ALIASES = {
    "credit_note_no": [
        "credit_note_no",
        "credit_note_number",
        "credit_no",
        "gutschrift_nr",
    ],
    "credit_date": ["credit_date", "gutschriftdatum"],
    "reference_invoice_no": [
        "reference_invoice_no",
        "related_invoice_no",
        "original_invoice_no",
        "invoice_no",
        "rechnung_nr",
    ],
    "related_invoice_date": [
        "related_invoice_date",
        "original_invoice_date",
        "invoice_date",
        "rechnungsdatum",
    ],
    "vendor_name": ["vendor_name", "supplier_name", "vendor", "lieferant"],
    "product_credited_raw": [
        "product_credited_raw",
        "product_credited",
        "credited_product",
        "product",
        "artikel",
    ],
    "qty_credited_kg": [
        "qty_credited_kg",
        "credited_qty_kg",
        "quantity_credited_kg",
        "gutschriftmenge_kg",
    ],
    "credit_unit_price_eur": [
        "credit_unit_price_eur",
        "credit_unit_price",
        "credit_price_per_kg_eur",
        "gutschrift_einzelpreis_eur",
        "unit_price_eur",
    ],
    "credit_line_total_eur": [
        "credit_line_total_eur",
        "credit_line_total",
        "credit_net_total_eur",
        "gutschrift_netto_eur",
        "line_total_eur",
    ],
    "credit_vat_eur": [
        "credit_vat_eur",
        "credit_vat",
        "gutschrift_mwst_eur",
        "vat_total_eur",
    ],
    "credit_gross_total_eur": [
        "credit_gross_total_eur",
        "credit_gross_total",
        "gutschrift_brutto_eur",
        "gross_total_eur",
    ],
    "original_invoice_qty_kg": [
        "original_invoice_qty_kg",
        "invoice_qty_kg",
        "original_qty_kg",
    ],
    "original_invoice_unit_price_eur": [
        "original_invoice_unit_price_eur",
        "original_invoice_unit_price",
        "invoice_unit_price_eur",
        "original_unit_price_eur",
    ],
    "credit_type": ["credit_type", "gutschrift_typ"],
    "reason_notes": ["reason_notes", "credit_reason", "notes", "bemerkung"],
}


def clean_numeric(series: pd.Series) -> pd.Series:
    return series.apply(_parse_numeric_value).astype(float)


def parse_dates(series: pd.Series) -> pd.Series:
    return series.apply(_parse_date_value)


def add_period_columns(df: pd.DataFrame, date_columns: Sequence[str]) -> pd.DataFrame:
    enriched = df.copy()
    period_source = parse_dates(_coalesce_columns(enriched, date_columns))
    enriched["year"] = period_source.dt.year.astype("Int64")
    enriched["month_number"] = period_source.dt.month.astype("Int64")
    enriched["month_name"] = period_source.dt.month_name().where(period_source.notna(), pd.NA)
    year_month = period_source.dt.strftime("%Y-%m")
    enriched["year_month"] = pd.Series(year_month, index=enriched.index).where(period_source.notna(), pd.NA)
    return enriched


def build_date_dimension(
    *,
    dates: Sequence[object] | pd.Series | None = None,
    start_date: object | None = None,
    end_date: object | None = None,
) -> pd.DataFrame:
    candidate_dates = pd.Series(dtype="datetime64[ns]")
    if dates is not None:
        candidate_series = dates if isinstance(dates, pd.Series) else pd.Series(list(dates))
        candidate_dates = parse_dates(candidate_series).dropna()

    resolved_start = _parse_date_value(start_date) if start_date is not None else pd.NaT
    resolved_end = _parse_date_value(end_date) if end_date is not None else pd.NaT

    if pd.isna(resolved_start) and not candidate_dates.empty:
        resolved_start = candidate_dates.min()
    if pd.isna(resolved_end) and not candidate_dates.empty:
        resolved_end = candidate_dates.max()
    if pd.isna(resolved_start) and pd.notna(resolved_end):
        resolved_start = resolved_end
    if pd.isna(resolved_end) and pd.notna(resolved_start):
        resolved_end = resolved_start
    if pd.isna(resolved_start) or pd.isna(resolved_end):
        return pd.DataFrame(columns=DATE_DIMENSION_COLUMNS)

    date_range = pd.date_range(
        start=pd.Timestamp(resolved_start).normalize(),
        end=pd.Timestamp(resolved_end).normalize(),
        freq="D",
    )
    if len(date_range) == 0:
        return pd.DataFrame(columns=DATE_DIMENSION_COLUMNS)

    dimension = pd.DataFrame({"date": date_range})
    dimension["year"] = dimension["date"].dt.year.astype("Int64")
    dimension["month_number"] = dimension["date"].dt.month.astype("Int64")
    dimension["month_name"] = dimension["date"].dt.month_name()
    dimension["month_short"] = dimension["date"].dt.strftime("%b")
    dimension["year_month_key"] = dimension["date"].dt.strftime("%Y-%m")
    dimension["year_month_label"] = dimension["date"].dt.strftime("%b %y")
    dimension["month_start_date"] = dimension["date"].dt.to_period("M").dt.to_timestamp()
    dimension["quarter"] = "Q" + dimension["date"].dt.quarter.astype(str)
    dimension["year_quarter_label"] = dimension["date"].dt.year.astype(str) + " " + dimension["quarter"]
    return dimension[DATE_DIMENSION_COLUMNS].reset_index(drop=True)


def build_month_dimension(
    *,
    dates: Sequence[object] | pd.Series | None = None,
    year_month_keys: Sequence[object] | pd.Series | None = None,
) -> pd.DataFrame:
    if year_month_keys is not None:
        year_month_series = year_month_keys if isinstance(year_month_keys, pd.Series) else pd.Series(list(year_month_keys))
        dates = pd.to_datetime(year_month_series.astype("string") + "-01", errors="coerce")

    date_dimension = build_date_dimension(dates=dates)
    if date_dimension.empty:
        return pd.DataFrame(columns=MONTH_DIMENSION_COLUMNS)

    month_dimension = (
        date_dimension.sort_values("date")
        .drop_duplicates("year_month_key")
        .reset_index(drop=True)
    )
    return month_dimension[MONTH_DIMENSION_COLUMNS]


def classify_issue_type(
    product_ordered_standard: object,
    product_invoiced_standard: object,
    qty_ordered_kg: float | None,
    qty_invoiced_kg: float | None,
    product_ordered_raw: object = pd.NA,
    product_invoiced_raw: object = pd.NA,
) -> str:
    ordered_name = _resolve_product_compare_value(product_ordered_standard, product_ordered_raw)
    invoiced_name = _resolve_product_compare_value(product_invoiced_standard, product_invoiced_raw)

    if ordered_name and invoiced_name and ordered_name != invoiced_name:
        return "name_mismatch"

    if pd.notna(qty_ordered_kg) and pd.notna(qty_invoiced_kg):
        difference = float(qty_invoiced_kg) - float(qty_ordered_kg)
        if np.isclose(difference, 0.0):
            return "matched"
        if difference < 0:
            return "short_supplied"
        if difference > 0:
            return "extra_supplied"

    return "quantity_mismatch"


def build_invoices_table(raw_orders_df: pd.DataFrame) -> pd.DataFrame:
    orders_base = _prepare_orders_base(raw_orders_df)
    invoice_lines = orders_base.loc[orders_base["invoice_no"].notna()].copy()

    if invoice_lines.empty:
        return pd.DataFrame(columns=INVOICE_COLUMNS)

    grouped = invoice_lines.groupby("invoice_no", dropna=True, sort=False)
    invoices = pd.DataFrame({"line_count": grouped.size()})

    invoice_level_fields = [
        "invoice_date",
        "delivery_date",
        "due_date",
        "order_date",
        "requested_delivery_date",
        "vendor_name",
        "vendor_email",
        "ordered_by",
        "net_total_eur",
        "vat_total_eur",
        "gross_total_eur",
    ]

    for field in invoice_level_fields:
        invoices[field] = grouped[field].agg(_first_non_null)

    raw_extra_net = grouped["extra_charged_net_total"].agg(_first_non_null)
    raw_extra_gross = grouped["extra_charged_gross_total"].agg(_first_non_null)
    line_extra_net = grouped["extra_charged_net_line"].sum(min_count=1)
    line_extra_gross = grouped["extra_charged_gross_line"].sum(min_count=1)

    invoices["extra_charged_net_total"] = raw_extra_net.fillna(line_extra_net).fillna(0.0)
    invoices["extra_charged_gross_total"] = raw_extra_gross.fillna(line_extra_gross).fillna(
        invoices["extra_charged_net_total"]
    )

    invoices = invoices.reset_index()
    invoices = add_period_columns(invoices, ["invoice_date", "order_date", "delivery_date"])
    invoices["line_count"] = invoices["line_count"].astype(int)

    return (
        invoices[INVOICE_COLUMNS]
        .sort_values(["invoice_date", "invoice_no"], na_position="last")
        .reset_index(drop=True)
    )


def build_orders_table(raw_orders_df: pd.DataFrame) -> pd.DataFrame:
    orders = _prepare_orders_base(raw_orders_df)
    orders = add_period_columns(orders, ["invoice_date", "order_date", "delivery_date"])

    return (
        orders[ORDER_COLUMNS]
        .sort_values(["invoice_date", "invoice_no", "order_line_id"], na_position="last")
        .reset_index(drop=True)
    )


def build_products_table(
    orders_df: pd.DataFrame,
    credits_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    product_frames = []

    for column in ("product_ordered_standard", "product_invoiced_standard"):
        if column in orders_df.columns:
            product_frames.append(orders_df[[column]].rename(columns={column: "product_standard_name"}))

    if credits_df is not None and "product_credited_standard" in credits_df.columns:
        product_frames.append(
            credits_df[["product_credited_standard"]].rename(
                columns={"product_credited_standard": "product_standard_name"}
            )
        )

    if not product_frames:
        return pd.DataFrame(columns=PRODUCT_COLUMNS)

    products = pd.concat(product_frames, ignore_index=True)
    products["product_standard_name"] = _clean_text(products["product_standard_name"])
    products = products.loc[products["product_standard_name"].notna()].drop_duplicates()

    if products.empty:
        return pd.DataFrame(columns=PRODUCT_COLUMNS)

    products["product_id"] = products["product_standard_name"].map(
        lambda name: PRODUCT_MASTER.get(name, {}).get("product_id", _slugify(name))
    )
    products["product_category"] = products["product_standard_name"].map(
        lambda name: PRODUCT_MASTER.get(name, {}).get("product_category", "Other")
    )
    products["unit"] = products["product_standard_name"].map(
        lambda name: PRODUCT_MASTER.get(name, {}).get("unit", "kg")
    )
    products["active_flag"] = True

    return products[PRODUCT_COLUMNS].sort_values("product_standard_name").reset_index(drop=True)


def build_credits_table(raw_credits_df: pd.DataFrame) -> pd.DataFrame:
    credits = _prepare_credits_base(raw_credits_df)
    credits = add_period_columns(credits, ["credit_date", "related_invoice_date"])

    return (
        credits[CREDIT_COLUMNS]
        .sort_values(["credit_date", "credit_note_no"], na_position="last")
        .reset_index(drop=True)
    )


def build_procurement_events_clean(
    raw_orders_df: pd.DataFrame,
    raw_credits_df: pd.DataFrame,
    *,
    tolerance: float = PRICE_CONSISTENCY_TOLERANCE,
) -> pd.DataFrame:
    events = _build_procurement_order_events(raw_orders_df)
    if events.empty:
        return pd.DataFrame(columns=PROCUREMENT_EVENT_COLUMNS)

    credit_rollup = _build_procurement_credit_rollup(raw_credits_df)
    if not credit_rollup.empty:
        events = events.merge(
            credit_rollup,
            left_on=["invoice_no", "vendor_key", "standardized_product_key"],
            right_on=["reference_invoice_no", "vendor_key", "standardized_product_key"],
            how="left",
        ).drop(columns=["reference_invoice_no"], errors="ignore")
    else:
        for column in [
            "gu_credit_note_no",
            "gu_credit_date",
            "gu_credit_type_raw",
            "gu_reason_notes",
            "gu_credit_unit_price_eur",
            "gu_original_invoice_unit_price_eur",
            "gu_original_invoice_qty_kg",
            "credited_qty",
            "credited_amount_net",
            "credited_amount",
            "gu_effective_qty_after_credit_kg",
        ]:
            events[column] = np.nan if column != "gu_credit_type_raw" else pd.NA

    events["gu_matched"] = events["gu_credit_note_no"].notna()

    classified = events.apply(
        lambda row: _classify_procurement_event(row, tolerance=tolerance),
        axis=1,
        result_type="expand",
    )
    classified.columns = [
        "gu_type",
        "has_trustworthy_replacement_price",
        "effective_qty",
        "effective_line_total_net",
        "effective_line_total",
        "effective_unit_price",
        "include_in_spend",
        "include_in_price_consistency",
        "include_in_issue_metrics",
        "correction_reason",
        "modeling_note",
    ]

    for column in classified.columns:
        events[column] = classified[column]

    bool_columns = [
        "gu_matched",
        "has_trustworthy_replacement_price",
        "include_in_spend",
        "include_in_price_consistency",
        "include_in_issue_metrics",
        "issue_flag",
    ]
    for column in bool_columns:
        events[column] = events[column].fillna(False).astype(bool)

    events = add_period_columns(events, ["invoice_date", "effective_event_date"])
    return (
        events[PROCUREMENT_EVENT_COLUMNS]
        .sort_values(
            ["invoice_date", "vendor_name", "standardized_product", "invoice_no"],
            na_position="last",
        )
        .reset_index(drop=True)
    )


def summarize_procurement_events_clean(
    procurement_events_df: pd.DataFrame,
    *,
    sample_size: int = 5,
) -> dict[str, object]:
    if procurement_events_df.empty:
        return {
            "raw_rows": 0,
            "matched_gu_rows": 0,
            "quantity_corrected_rows": 0,
            "price_corrected_rows": 0,
            "full_reversal_rows": 0,
            "ambiguous_rows": 0,
            "sample_rows": [],
        }

    sample_columns = [
        "invoice_no",
        "vendor_name",
        "standardized_product",
        "invoice_qty",
        "invoice_unit_price",
        "invoice_line_total",
        "gu_matched",
        "gu_type",
        "credited_qty",
        "credited_amount",
        "effective_qty",
        "effective_unit_price",
        "effective_line_total",
    ]
    sample_rows = procurement_events_df[sample_columns].head(sample_size).to_dict(orient="records")

    return {
        "raw_rows": int(len(procurement_events_df)),
        "matched_gu_rows": int(procurement_events_df["gu_matched"].sum()),
        "quantity_corrected_rows": int((procurement_events_df["gu_type"] == "quantity_correction_only").sum()),
        "price_corrected_rows": int(
            (procurement_events_df["gu_type"] == "trustworthy_price_correction").sum()
        ),
        "full_reversal_rows": int((procurement_events_df["gu_type"] == "full_reversal").sum()),
        "ambiguous_rows": int((procurement_events_df["gu_type"] == "ambiguous_gu_adjustment").sum()),
        "sample_rows": sample_rows,
    }


def validate_invoice_total_deduplication(raw_orders_df: pd.DataFrame) -> dict[str, float | int]:
    """
    Compare naive raw totals vs the invoice-grain table to confirm totals are counted once.
    """
    orders_base = _prepare_orders_base(raw_orders_df)
    invoice_lines = orders_base.loc[orders_base["invoice_no"].notna()].copy()
    invoices = build_invoices_table(raw_orders_df)
    results: dict[str, float | int] = {"invoice_count": int(invoices["invoice_no"].nunique())}

    for field in ("net_total_eur", "vat_total_eur", "gross_total_eur"):
        expected_total = (
            invoice_lines.groupby("invoice_no", dropna=True)[field].agg(_first_non_null).sum(min_count=1)
        )
        actual_total = invoices[field].sum(min_count=1)
        naive_raw_total = invoice_lines[field].sum(min_count=1)

        if not np.isclose(expected_total, actual_total, equal_nan=True):
            raise ValueError(
                f"Invoice totals are not deduplicated correctly for {field}. "
                f"Expected {expected_total}, got {actual_total}."
            )

        results[f"naive_raw_{field}"] = float(np.nan_to_num(naive_raw_total, nan=0.0))
        results[f"deduplicated_{field}"] = float(np.nan_to_num(actual_total, nan=0.0))
        results[f"overcount_removed_{field}"] = float(
            np.nan_to_num(naive_raw_total, nan=0.0) - np.nan_to_num(actual_total, nan=0.0)
        )

    return results


def _prepare_orders_base(raw_orders_df: pd.DataFrame) -> pd.DataFrame:
    raw = normalize_column_names(raw_orders_df)
    base = pd.DataFrame(index=raw.index)

    text_fields = [
        "order_line_id",
        "invoice_no",
        "vendor_name",
        "vendor_email",
        "ordered_by",
        "order_sent_time",
        "product_ordered_raw",
        "product_invoiced_raw",
        "tally_status_raw",
    ]
    date_fields = [
        "invoice_date",
        "delivery_date",
        "due_date",
        "order_date",
        "requested_delivery_date",
    ]
    numeric_fields = [
        "qty_ordered_kg",
        "qty_invoiced_kg",
        "unit_price_eur",
        "line_total_eur",
        "net_total_eur",
        "vat_total_eur",
        "gross_total_eur",
        "extra_charged_net_total",
        "extra_charged_gross_total",
        "extra_charged_net_line",
        "extra_charged_gross_line",
    ]

    for field in text_fields:
        base[field] = _clean_text(_coalesce_columns(raw, ORDER_FIELD_ALIASES[field]))

    base["invoice_no"] = _clean_document_number(base["invoice_no"])
    base["order_line_id"] = _clean_identifier(base["order_line_id"])

    for field in date_fields:
        base[field] = parse_dates(_coalesce_columns(raw, ORDER_FIELD_ALIASES[field]))

    for field in numeric_fields:
        base[field] = clean_numeric(_coalesce_columns(raw, ORDER_FIELD_ALIASES[field]))

    base = _drop_empty_rows(
        base,
        [
            "invoice_no",
            "order_date",
            "vendor_name",
            "product_ordered_raw",
            "product_invoiced_raw",
            "qty_ordered_kg",
            "qty_invoiced_kg",
            "net_total_eur",
            "gross_total_eur",
        ],
    )

    base["product_ordered_standard"] = base["product_ordered_raw"].apply(standardize_product_name)
    base["product_invoiced_standard"] = base["product_invoiced_raw"].apply(standardize_product_name)

    base = _drop_empty_rows(
        base,
        [
            "invoice_no",
            "product_ordered_raw",
            "product_invoiced_raw",
            "qty_ordered_kg",
            "qty_invoiced_kg",
            "unit_price_eur",
            "line_total_eur",
            "net_total_eur",
            "gross_total_eur",
        ],
    )
    base = base.loc[
        base[
            [
                "invoice_no",
                "product_ordered_raw",
                "product_invoiced_raw",
                "qty_ordered_kg",
                "qty_invoiced_kg",
            ]
        ]
        .notna()
        .any(axis=1)
    ].copy()

    base["gross_total_eur"] = base["gross_total_eur"].fillna(base["net_total_eur"] + base["vat_total_eur"])
    base["vat_total_eur"] = base["vat_total_eur"].fillna(base["gross_total_eur"] - base["net_total_eur"])

    fallback_line_total = base["qty_invoiced_kg"].fillna(base["qty_ordered_kg"]) * base["unit_price_eur"]
    base["line_total_eur"] = base["line_total_eur"].fillna(fallback_line_total)
    base["qty_difference_kg"] = base["qty_invoiced_kg"] - base["qty_ordered_kg"]

    derived_extra_charge = (
        base["qty_difference_kg"].clip(lower=0).fillna(0.0) * base["unit_price_eur"].fillna(0.0)
    )
    base["extra_charged_net_line"] = base["extra_charged_net_line"].fillna(derived_extra_charge)
    base["extra_charged_gross_line"] = base["extra_charged_gross_line"].fillna(
        base["extra_charged_net_line"]
    )

    generated_order_line_id = _generate_order_line_id(base)
    base["order_line_id"] = base["order_line_id"].fillna(generated_order_line_id)

    issue_types = [
        classify_issue_type(
            ordered_name,
            invoiced_name,
            qty_ordered,
            qty_invoiced,
            ordered_raw,
            invoiced_raw,
        )
        for ordered_name, invoiced_name, qty_ordered, qty_invoiced, ordered_raw, invoiced_raw in zip(
            base["product_ordered_standard"],
            base["product_invoiced_standard"],
            base["qty_ordered_kg"],
            base["qty_invoiced_kg"],
            base["product_ordered_raw"],
            base["product_invoiced_raw"],
        )
    ]
    base["issue_type"] = pd.Series(issue_types, index=base.index, dtype="string")
    base["issue_flag"] = (base["issue_type"] != "matched").astype(bool)

    return base


def _prepare_credits_base(raw_credits_df: pd.DataFrame) -> pd.DataFrame:
    raw = normalize_column_names(raw_credits_df)
    base = pd.DataFrame(index=raw.index)

    text_fields = [
        "credit_note_no",
        "reference_invoice_no",
        "vendor_name",
        "product_credited_raw",
        "credit_type",
        "reason_notes",
    ]
    date_fields = ["credit_date", "related_invoice_date"]
    numeric_fields = [
        "qty_credited_kg",
        "credit_unit_price_eur",
        "credit_line_total_eur",
        "credit_vat_eur",
        "credit_gross_total_eur",
        "original_invoice_qty_kg",
        "original_invoice_unit_price_eur",
    ]

    for field in text_fields:
        base[field] = _clean_text(_coalesce_columns(raw, CREDIT_FIELD_ALIASES[field]))

    base["credit_note_no"] = _clean_document_number(base["credit_note_no"])
    base["reference_invoice_no"] = _clean_document_number(base["reference_invoice_no"])

    for field in date_fields:
        base[field] = parse_dates(_coalesce_columns(raw, CREDIT_FIELD_ALIASES[field]))

    for field in numeric_fields:
        base[field] = clean_numeric(_coalesce_columns(raw, CREDIT_FIELD_ALIASES[field]))

    base = _drop_empty_rows(
        base,
        [
            "credit_note_no",
            "reference_invoice_no",
            "vendor_name",
            "product_credited_raw",
            "qty_credited_kg",
            "credit_line_total_eur",
            "credit_gross_total_eur",
        ],
    )

    base["product_credited_standard"] = base["product_credited_raw"].apply(standardize_product_name)
    base["credit_line_total_eur"] = base["credit_line_total_eur"].fillna(
        base["qty_credited_kg"] * base["credit_unit_price_eur"]
    )
    base["credit_gross_total_eur"] = base["credit_gross_total_eur"].fillna(
        base["credit_line_total_eur"] + base["credit_vat_eur"]
    )
    base["effective_qty_after_credit_kg"] = base["original_invoice_qty_kg"] - base["qty_credited_kg"]
    base["credit_type"] = base["credit_type"].fillna("credit")

    return base


def _build_procurement_order_events(raw_orders_df: pd.DataFrame) -> pd.DataFrame:
    orders = _prepare_orders_base(raw_orders_df)
    if orders.empty:
        return pd.DataFrame(columns=PROCUREMENT_EVENT_COLUMNS)

    orders = orders.copy()
    standardized_product = orders[["product_invoiced_standard", "product_ordered_standard"]].bfill(axis=1).iloc[:, 0]
    raw_product_fallback = orders[["product_invoiced_raw", "product_ordered_raw"]].bfill(axis=1).iloc[:, 0]
    orders["standardized_product"] = standardized_product.fillna(raw_product_fallback)
    orders["standardized_product_key"] = _normalize_compare_series(orders["standardized_product"])
    orders["vendor_key"] = _normalize_compare_series(orders["vendor_name"])
    orders["effective_event_date"] = orders[["invoice_date", "order_date", "delivery_date"]].bfill(axis=1).iloc[:, 0]
    orders["invoice_qty"] = orders["qty_invoiced_kg"].fillna(orders["qty_ordered_kg"])

    order_events = (
        orders.groupby(
            ["invoice_no", "vendor_name", "vendor_key", "standardized_product", "standardized_product_key"],
            dropna=False,
            sort=False,
        )
        .agg(
            invoice_date=("invoice_date", _first_non_null),
            effective_event_date=("effective_event_date", "min"),
            ordered_qty=("qty_ordered_kg", "sum"),
            invoice_qty=("invoice_qty", "sum"),
            invoice_line_total_net=("line_total_eur", lambda values: values.sum(min_count=1)),
            invoice_unit_price_mean=("unit_price_eur", "mean"),
            issue_flag=("issue_flag", "max"),
            issue_type=("issue_type", _combine_text_values),
        )
        .reset_index()
    )

    weighted_price = np.where(
        order_events["invoice_qty"].notna()
        & (order_events["invoice_qty"] > 0)
        & order_events["invoice_line_total_net"].notna(),
        order_events["invoice_line_total_net"] / order_events["invoice_qty"],
        order_events["invoice_unit_price_mean"],
    )
    order_events["invoice_unit_price"] = pd.Series(weighted_price, index=order_events.index).where(
        pd.Series(weighted_price, index=order_events.index) > 0,
        order_events["invoice_unit_price_mean"],
    )
    order_events = order_events.drop(columns=["invoice_unit_price_mean"])

    invoices = build_invoices_table(raw_orders_df)[["invoice_no", "net_total_eur", "gross_total_eur"]].copy()
    order_events = order_events.merge(invoices, on="invoice_no", how="left")

    invoice_net_basis = order_events["net_total_eur"].copy()
    group_net_basis = order_events.groupby("invoice_no", dropna=False)["invoice_line_total_net"].transform("sum")
    invoice_net_basis = invoice_net_basis.where(invoice_net_basis.notna() & (invoice_net_basis > 0), group_net_basis)
    gross_multiplier = np.where(
        invoice_net_basis.notna()
        & (invoice_net_basis > 0)
        & order_events["gross_total_eur"].notna()
        & (order_events["gross_total_eur"] > 0),
        order_events["gross_total_eur"] / invoice_net_basis,
        1.0,
    )
    order_events["invoice_gross_multiplier"] = pd.Series(gross_multiplier, index=order_events.index)
    order_events["invoice_line_total"] = (
        order_events["invoice_line_total_net"].fillna(0.0) * order_events["invoice_gross_multiplier"]
    )

    return order_events


def _build_procurement_credit_rollup(raw_credits_df: pd.DataFrame) -> pd.DataFrame:
    credits = _prepare_credits_base(raw_credits_df)
    if credits.empty:
        return pd.DataFrame()

    credits = credits.copy()
    credited_product = credits["product_credited_standard"].fillna(credits["product_credited_raw"])
    credits["standardized_product_key"] = _normalize_compare_series(credited_product)
    credits["vendor_key"] = _normalize_compare_series(credits["vendor_name"])
    credits = credits.loc[credits["reference_invoice_no"].notna() & credits["standardized_product_key"].ne("")]
    if credits.empty:
        return pd.DataFrame()

    credits = credits.sort_values(
        ["reference_invoice_no", "vendor_key", "standardized_product_key", "credit_date", "credit_note_no"],
        na_position="last",
    )

    return (
        credits.groupby(
            ["reference_invoice_no", "vendor_key", "standardized_product_key"],
            dropna=False,
            sort=False,
        )
        .agg(
            gu_credit_note_no=("credit_note_no", _combine_text_values),
            gu_credit_date=("credit_date", "last"),
            gu_credit_type_raw=("credit_type", _combine_text_values),
            gu_reason_notes=("reason_notes", _combine_text_values),
            gu_credit_unit_price_eur=("credit_unit_price_eur", "last"),
            gu_original_invoice_unit_price_eur=("original_invoice_unit_price_eur", "last"),
            gu_original_invoice_qty_kg=("original_invoice_qty_kg", "last"),
            credited_qty=("qty_credited_kg", lambda values: values.abs().sum(min_count=1)),
            credited_amount_net=("credit_line_total_eur", lambda values: values.abs().sum(min_count=1)),
            credited_amount=("credit_gross_total_eur", lambda values: values.abs().sum(min_count=1)),
            gu_effective_qty_after_credit_kg=("effective_qty_after_credit_kg", "last"),
        )
        .reset_index()
    )


def _classify_procurement_event(row: pd.Series, *, tolerance: float) -> pd.Series:
    original_unit_price = _first_positive_value(
        row.get("gu_original_invoice_unit_price_eur"),
        row.get("invoice_unit_price"),
    )
    invoice_line_total_net = _coerce_non_negative_float(row.get("invoice_line_total_net"))
    invoice_line_total = _coerce_non_negative_float(row.get("invoice_line_total"))
    original_qty = _resolve_base_quantity(
        row.get("gu_original_invoice_qty_kg"),
        row.get("invoice_qty"),
        line_total_net=invoice_line_total_net,
        unit_price=original_unit_price,
    )
    effective_qty_after_credit = row.get("gu_effective_qty_after_credit_kg")
    credited_qty = _resolve_credited_qty(
        credited_qty=row.get("credited_qty"),
        original_qty=original_qty,
        effective_qty_after_credit=effective_qty_after_credit,
    )
    credited_amount_net = _coerce_non_negative_float(row.get("credited_amount_net"))
    credited_amount = _coerce_non_negative_float(row.get("credited_amount"))
    credit_unit_price = _first_positive_value(row.get("gu_credit_unit_price_eur"))
    gross_multiplier = _first_positive_value(row.get("invoice_gross_multiplier"), 1.0)
    full_credit_type = _looks_like_full_credit(row.get("gu_credit_type_raw"))
    has_trustworthy_replacement_price = _has_trustworthy_replacement_price(
        row.get("gu_reason_notes"),
        credit_unit_price,
        original_unit_price,
        tolerance=tolerance,
    )

    raw_result = {
        "gu_type": "no_gu_match",
        "has_trustworthy_replacement_price": False,
        "effective_qty": original_qty,
        "effective_line_total_net": invoice_line_total_net,
        "effective_line_total": invoice_line_total,
        "effective_unit_price": original_unit_price,
        "include_in_spend": bool(pd.notna(invoice_line_total) and invoice_line_total >= 0),
        "include_in_price_consistency": bool(pd.notna(original_unit_price) and original_unit_price > 0),
        "include_in_issue_metrics": True,
        "correction_reason": "",
        "modeling_note": "No GU match. Invoice event kept as-is.",
    }

    if not bool(row.get("gu_matched")):
        return pd.Series(raw_result)

    full_reversal = _is_full_reversal(
        credited_qty=credited_qty,
        original_qty=original_qty,
        effective_qty_after_credit=effective_qty_after_credit,
        full_credit_type=full_credit_type,
        tolerance=tolerance,
    )
    same_price = _prices_within_tolerance(credit_unit_price, original_unit_price, tolerance=tolerance)
    quantity_correction_only = (
        pd.notna(credited_qty)
        and credited_qty > 0
        and not full_reversal
        and not has_trustworthy_replacement_price
        and (pd.isna(credit_unit_price) or same_price)
    )
    correction_reason = _normalize_optional_text(row.get("gu_reason_notes"))

    if quantity_correction_only:
        effective_qty = _derive_effective_qty(
            original_qty=original_qty,
            credited_qty=credited_qty,
            effective_qty_after_credit=effective_qty_after_credit,
        )
        effective_line_total_net = _derive_effective_line_total(
            original_total=invoice_line_total_net,
            credited_total=credited_amount_net,
            effective_qty=effective_qty,
            unit_price=original_unit_price,
        )
        effective_line_total = _derive_effective_line_total(
            original_total=invoice_line_total,
            credited_total=credited_amount,
            effective_qty=effective_qty,
            unit_price=original_unit_price * gross_multiplier if pd.notna(original_unit_price) else np.nan,
        )
        return pd.Series(
            {
                "gu_type": "quantity_correction_only",
                "has_trustworthy_replacement_price": False,
                "effective_qty": effective_qty,
                "effective_line_total_net": effective_line_total_net,
                "effective_line_total": effective_line_total,
                "effective_unit_price": original_unit_price,
                "include_in_spend": True,
                "include_in_price_consistency": bool(
                    pd.notna(original_unit_price) and original_unit_price > 0
                ),
                "include_in_issue_metrics": True,
                "correction_reason": correction_reason,
                "modeling_note": "Quantity-only GU adjustment. Invoice price kept; spend reduced to corrected quantity/value.",
            }
        )

    if has_trustworthy_replacement_price and pd.notna(credit_unit_price) and credit_unit_price > 0:
        effective_qty = _derive_effective_qty(
            original_qty=original_qty,
            credited_qty=np.nan,
            effective_qty_after_credit=effective_qty_after_credit,
        )
        effective_line_total_net = (
            effective_qty * credit_unit_price if pd.notna(effective_qty) and pd.notna(credit_unit_price) else np.nan
        )
        effective_line_total = (
            effective_line_total_net * gross_multiplier
            if pd.notna(effective_line_total_net) and pd.notna(gross_multiplier)
            else np.nan
        )
        return pd.Series(
            {
                "gu_type": "trustworthy_price_correction",
                "has_trustworthy_replacement_price": True,
                "effective_qty": effective_qty,
                "effective_line_total_net": effective_line_total_net,
                "effective_line_total": effective_line_total,
                "effective_unit_price": credit_unit_price,
                "include_in_spend": bool(pd.notna(effective_line_total) and effective_line_total >= 0),
                "include_in_price_consistency": True,
                "include_in_issue_metrics": True,
                "correction_reason": correction_reason,
                "modeling_note": "GU explicitly indicates a trustworthy replacement price. Invoice price replaced conservatively.",
            }
        )

    if full_reversal:
        return pd.Series(
            {
                "gu_type": "full_reversal",
                "has_trustworthy_replacement_price": False,
                "effective_qty": 0.0,
                "effective_line_total_net": 0.0,
                "effective_line_total": 0.0,
                "effective_unit_price": np.nan,
                "include_in_spend": True,
                "include_in_price_consistency": False,
                "include_in_issue_metrics": False,
                "correction_reason": correction_reason,
                "modeling_note": "Full reversal or effective quantity reduced to zero. Event excluded from corrected metrics.",
            }
        )

    return pd.Series(
        {
            "gu_type": "ambiguous_gu_adjustment",
            "has_trustworthy_replacement_price": False,
            "effective_qty": original_qty,
            "effective_line_total_net": invoice_line_total_net,
            "effective_line_total": invoice_line_total,
            "effective_unit_price": original_unit_price,
            "include_in_spend": False,
            "include_in_price_consistency": False,
            "include_in_issue_metrics": True,
            "correction_reason": correction_reason,
            "modeling_note": "Ambiguous GU adjustment. Raw invoice values preserved, but the event is excluded from spend and price consistency metrics.",
        }
    )


def _coalesce_columns(df: pd.DataFrame, candidates: Sequence[str]) -> pd.Series:
    existing = [column for column in candidates if column in df.columns]
    if not existing:
        return pd.Series(pd.NA, index=df.index)
    if len(existing) == 1:
        return df[existing[0]]
    return df[existing].bfill(axis=1).iloc[:, 0]


def _clean_text(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.strip()
    return cleaned.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "NaT": pd.NA})


def _drop_empty_rows(df: pd.DataFrame, subset_columns: Sequence[str]) -> pd.DataFrame:
    present_columns = [column for column in subset_columns if column in df.columns]
    if not present_columns:
        return df.copy()
    return df.dropna(how="all", subset=present_columns).copy()


def _clean_identifier(series: pd.Series) -> pd.Series:
    cleaned = _clean_text(series)
    return cleaned.str.replace(r"\s+", " ", regex=True)


def _clean_document_number(series: pd.Series) -> pd.Series:
    cleaned = _clean_identifier(series)
    return cleaned.str.upper()


def _parse_numeric_value(value: object) -> float:
    if pd.isna(value):
        return np.nan

    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return float(value)

    text = str(value).strip()
    if not text:
        return np.nan

    if text in {"-", "–", "—", "--"}:
        return np.nan

    is_negative = text.startswith("(") and text.endswith(")")
    if is_negative:
        text = text[1:-1]

    text = text.replace("\u00a0", "").replace(" ", "")
    text = re.sub(r"[^0-9,.\-]", "", text)

    if not text or text in {"-", ".", ","}:
        return np.nan

    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        text = text.replace(",", ".")

    try:
        numeric_value = float(text)
        return -numeric_value if is_negative else numeric_value
    except ValueError:
        return np.nan


def _parse_date_value(value: object) -> pd.Timestamp | pd.NaT:
    if pd.isna(value):
        return pd.NaT

    if isinstance(value, pd.Timestamp):
        return value

    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        numeric_value = float(value)
        if 20_000 <= numeric_value <= 60_000:
            return pd.Timestamp("1899-12-30") + pd.to_timedelta(numeric_value, unit="D")

    if isinstance(value, str):
        text = value.strip()
        if not text:
            return pd.NaT
        if re.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}", text):
            return pd.to_datetime(text, errors="coerce", yearfirst=True)
        return pd.to_datetime(text, errors="coerce", dayfirst=True)

    return pd.to_datetime(value, errors="coerce", dayfirst=True)


def _first_non_null(series: pd.Series):
    non_null_values = series.dropna()
    if non_null_values.empty:
        return np.nan
    return non_null_values.iloc[0]


def _generate_order_line_id(base: pd.DataFrame) -> pd.Series:
    sequence = base.groupby(base["invoice_no"].fillna("__missing__")).cumcount().add(1)
    fallback_ids = pd.Series(
        [f"LINE-{idx:06d}" for idx in range(1, len(base) + 1)],
        index=base.index,
        dtype="string",
    )
    invoice_ids = (
        base["invoice_no"].astype("string")
        + "-L"
        + sequence.astype(str).str.zfill(3).astype("string")
    )
    return invoice_ids.where(base["invoice_no"].notna(), fallback_ids)


def _normalize_compare_value(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().casefold()


def _normalize_compare_series(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.casefold().fillna("")


def _resolve_product_compare_value(standard_value: object, raw_value: object) -> str:
    standard_name = _normalize_compare_value(standard_value)
    if standard_name:
        return standard_name
    return _normalize_compare_value(raw_value)


def _combine_text_values(series: pd.Series) -> str:
    values = [str(value).strip() for value in series.dropna() if str(value).strip()]
    if not values:
        return ""
    return " | ".join(dict.fromkeys(values))


def _normalize_optional_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().casefold()


def _coerce_non_negative_float(value: object) -> float:
    if pd.isna(value):
        return np.nan
    numeric_value = float(value)
    return abs(numeric_value)


def _first_positive_value(*values: object) -> float:
    for value in values:
        if pd.notna(value) and float(value) > 0:
            return float(value)
    return np.nan


def _resolve_base_quantity(
    *values: object,
    line_total_net: object = np.nan,
    unit_price: object = np.nan,
) -> float:
    quantity = _first_positive_value(*values)
    if pd.notna(quantity):
        return quantity
    if pd.notna(line_total_net) and pd.notna(unit_price) and float(unit_price) > 0:
        derived_quantity = float(line_total_net) / float(unit_price)
        if derived_quantity > 0:
            return derived_quantity
    return np.nan


def _resolve_credited_qty(
    *,
    credited_qty: object,
    original_qty: object,
    effective_qty_after_credit: object,
) -> float:
    resolved_qty = _first_positive_value(credited_qty)
    if pd.notna(resolved_qty):
        return resolved_qty
    if pd.notna(original_qty) and pd.notna(effective_qty_after_credit):
        return max(float(original_qty) - float(effective_qty_after_credit), 0.0)
    return np.nan


def _derive_effective_qty(
    *,
    original_qty: object,
    credited_qty: object,
    effective_qty_after_credit: object,
) -> float:
    if pd.notna(effective_qty_after_credit):
        return max(float(effective_qty_after_credit), 0.0)
    if pd.notna(original_qty) and pd.notna(credited_qty):
        return max(float(original_qty) - float(credited_qty), 0.0)
    if pd.notna(original_qty):
        return float(original_qty)
    return np.nan


def _derive_effective_line_total(
    *,
    original_total: object,
    credited_total: object,
    effective_qty: object,
    unit_price: object,
) -> float:
    if pd.notna(original_total) and pd.notna(credited_total):
        return max(float(original_total) - abs(float(credited_total)), 0.0)
    if pd.notna(effective_qty) and pd.notna(unit_price):
        return max(float(effective_qty) * float(unit_price), 0.0)
    if pd.notna(original_total):
        return max(float(original_total), 0.0)
    return np.nan


def _looks_like_full_credit(value: object) -> bool:
    normalized = _normalize_optional_text(value)
    return any(token in normalized for token in ["full", "voll", "reversal", "storno"])


def _is_full_reversal(
    *,
    credited_qty: float,
    original_qty: float,
    effective_qty_after_credit: object,
    full_credit_type: bool,
    tolerance: float,
) -> bool:
    if pd.notna(effective_qty_after_credit) and float(effective_qty_after_credit) <= 0:
        return True
    if full_credit_type:
        return True
    if pd.notna(credited_qty) and pd.notna(original_qty) and float(original_qty) > 0:
        difference_ratio = abs(float(credited_qty) - float(original_qty)) / float(original_qty)
        return difference_ratio <= tolerance
    return False


def _prices_within_tolerance(current_price: float, reference_price: float, *, tolerance: float) -> bool:
    if pd.isna(current_price) or pd.isna(reference_price) or float(reference_price) == 0:
        return False
    relative_difference = abs(float(current_price) - float(reference_price)) / abs(float(reference_price))
    return relative_difference <= tolerance


def _has_trustworthy_replacement_price(
    reason_notes: object,
    credit_unit_price: float,
    original_unit_price: float,
    *,
    tolerance: float,
) -> bool:
    if pd.isna(credit_unit_price) or pd.isna(original_unit_price):
        return False
    if _prices_within_tolerance(credit_unit_price, original_unit_price, tolerance=tolerance):
        return False

    normalized_reason = _normalize_optional_text(reason_notes)
    replacement_keywords = [
        "corrected unit price",
        "correct final price",
        "corrected final price",
        "replacement price",
        "new unit price",
        "new final price",
        "repriced",
        "price corrected",
        "price correction",
        "unit price correction",
        "preiskorrektur",
        "preis korrigiert",
        "neuer preis",
        "korrekter preis",
    ]
    return any(keyword in normalized_reason for keyword in replacement_keywords)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    return f"prod_{slug}"
