from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd


# Make `utils/` imports work when the script is run directly:
# `python scripts/run_model_preview.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.app_config import load_app_config
from utils.data_loader import load_credits_data, load_orders_data
from utils.data_model import (
    build_credits_table,
    build_invoices_table,
    build_orders_table,
    build_products_table,
    validate_invoice_total_deduplication,
)
from utils.metrics_builder import (
    build_issue_summary,
    build_product_frequency_summary,
    build_spend_summary,
)


SUPPORTED_EXTENSIONS = [".csv", ".xlsx", ".xls"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Preview the procurement data model outputs from local raw files "
            "or published CSV URLs for orders and credits data."
        )
    )
    parser.add_argument(
        "--data-dir",
        default=str(PROJECT_ROOT / "data"),
        help=(
            "Folder containing local orders_raw.* and credits_raw.* files. "
            "Used when --orders-url is not provided."
        ),
    )
    parser.add_argument(
        "--orders-url",
        help=(
            "Published CSV URL for raw orders data, for example a published "
            "Google Sheets CSV link. When provided, this overrides configured "
            "defaults and local orders_raw.* discovery."
        ),
    )
    parser.add_argument(
        "--credits-url",
        help=(
            "Published CSV URL for raw credits data, for example the published "
            "CSV link for the GU sheet. When provided, this overrides "
            "configured defaults, --credits-file, and local credits_raw.* discovery."
        ),
    )
    parser.add_argument(
        "--credits-file",
        help=(
            "Optional local path to a credits raw file. If omitted, the script "
            "falls back to credits_raw.* discovery inside --data-dir when "
            "--credits-url is not provided."
        ),
    )
    parser.add_argument(
        "--orders-sheet",
        default=0,
        help=(
            "Excel sheet name or index for the local orders file. Ignored for CSV "
            "and ignored when --orders-url is used."
        ),
    )
    parser.add_argument(
        "--credits-sheet",
        default=0,
        help="Excel sheet name or index for the credits file. Ignored for CSV.",
    )
    parser.add_argument(
        "--top-products",
        type=int,
        default=10,
        help="Number of product frequency rows to print.",
    )
    return parser.parse_args()


def find_data_file(data_dir: Path, stem: str, *, required: bool) -> Path | None:
    matches = [data_dir / f"{stem}{extension}" for extension in SUPPORTED_EXTENSIONS]
    existing_files = [path for path in matches if path.exists()]

    if not existing_files:
        if required:
            supported = ", ".join(f"{stem}{extension}" for extension in SUPPORTED_EXTENSIONS)
            raise FileNotFoundError(f"Could not find any of: {supported} in {data_dir}")
        return None

    return existing_files[0]


def print_section(title: str) -> None:
    print(f"\n{'=' * 20} {title} {'=' * 20}")


def is_remote_source(source: str | None) -> bool:
    return bool(source and source.startswith(("http://", "https://")))


def normalize_sheet_reference(value: str | int) -> str | int:
    if isinstance(value, int):
        return value

    text = str(value).strip()
    if text.isdigit():
        return int(text)
    return text


def print_table_preview(name: str, dataframe: pd.DataFrame) -> None:
    print_section(name)
    print(f"Rows: {len(dataframe):,}")
    print(f"Columns ({len(dataframe.columns)}): {list(dataframe.columns)}")
    print("First 5 rows:")

    if dataframe.empty:
        print("(empty)")
        return

    print(dataframe.head(5).to_string(index=False))


def print_dataframe_sample(name: str, dataframe: pd.DataFrame, row_limit: int = 10) -> None:
    print_section(name)
    if dataframe.empty:
        print("(empty)")
        return

    print(dataframe.head(row_limit).to_string(index=False))


def safe_credit_total(credits_df: pd.DataFrame) -> float:
    if credits_df.empty:
        return 0.0

    return float(credits_df["credit_gross_total_eur"].fillna(0.0).sum())


def validate_orders_dataframe(raw_orders_df: pd.DataFrame, source_label: str) -> None:
    if not isinstance(raw_orders_df, pd.DataFrame):
        raise TypeError(f"Orders source did not load into a pandas DataFrame: {source_label}")
    if raw_orders_df.empty:
        raise ValueError(f"Orders data loaded from {source_label} is empty.")
    if len(raw_orders_df.columns) == 0:
        raise ValueError(f"Orders data loaded from {source_label} has no columns.")


def validate_optional_dataframe(
    raw_df: pd.DataFrame,
    source_label: str,
    dataset_name: str,
) -> None:
    if not isinstance(raw_df, pd.DataFrame):
        raise TypeError(f"{dataset_name} source did not load into a pandas DataFrame: {source_label}")
    if raw_df.empty:
        raise ValueError(f"{dataset_name} data loaded from {source_label} is empty.")
    if len(raw_df.columns) == 0:
        raise ValueError(f"{dataset_name} data loaded from {source_label} has no columns.")


def resolve_local_file(path_text: str) -> Path:
    file_path = Path(path_text).expanduser().resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    return file_path


def load_raw_inputs(
    *,
    data_dir: Path,
    orders_url: str | None,
    credits_url: str | None,
    credits_file: str | None,
    orders_sheet: str | int,
    credits_sheet: str | int,
) -> tuple[pd.DataFrame, pd.DataFrame, str, str | None]:
    if orders_url:
        orders_source = orders_url.strip()
        raw_orders_df = load_orders_data(orders_source)
    else:
        orders_path = find_data_file(data_dir, "orders_raw", required=True)
        orders_source = str(orders_path)
        raw_orders_df = load_orders_data(orders_path, sheet_name=orders_sheet)

    validate_orders_dataframe(raw_orders_df, orders_source)

    if credits_url:
        credits_source = credits_url.strip()
        raw_credits_df = load_credits_data(credits_source)
        validate_optional_dataframe(raw_credits_df, credits_source, "Credits")
        return raw_orders_df, raw_credits_df, orders_source, credits_source

    if credits_file:
        credits_path = resolve_local_file(credits_file)
        raw_credits_df = load_credits_data(credits_path, sheet_name=credits_sheet)
        validate_optional_dataframe(raw_credits_df, str(credits_path), "Credits")
        return raw_orders_df, raw_credits_df, orders_source, str(credits_path)

    credits_path = find_data_file(data_dir, "credits_raw", required=False)

    if credits_path is None:
        raw_credits_df = pd.DataFrame()
        credits_source = None
    else:
        raw_credits_df = load_credits_data(credits_path, sheet_name=credits_sheet)
        credits_source = str(credits_path)
        validate_optional_dataframe(raw_credits_df, credits_source, "Credits")

    return raw_orders_df, raw_credits_df, orders_source, credits_source


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir).expanduser().resolve()
    orders_sheet = normalize_sheet_reference(args.orders_sheet)
    credits_sheet = normalize_sheet_reference(args.credits_sheet)
    app_config = load_app_config()
    resolved_orders_url = args.orders_url or app_config.orders_url
    resolved_credits_url = args.credits_url or (None if args.credits_file else app_config.credits_url)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.max_colwidth", 60)

    raw_orders_df, raw_credits_df, orders_source, credits_source = load_raw_inputs(
        data_dir=data_dir,
        orders_url=resolved_orders_url,
        credits_url=resolved_credits_url,
        credits_file=args.credits_file,
        orders_sheet=orders_sheet,
        credits_sheet=credits_sheet,
    )

    # Build the four core model tables.
    invoices_df = build_invoices_table(raw_orders_df)
    orders_df = build_orders_table(raw_orders_df)
    credits_df = build_credits_table(raw_credits_df)
    products_df = build_products_table(orders_df, credits_df)

    # Build a few summary outputs for quick inspection before the UI exists.
    monthly_invoice_summary = build_spend_summary(invoices_df, by_period=True)
    issue_summary = build_issue_summary(orders_df)
    top_product_frequency = build_product_frequency_summary(orders_df).head(args.top_products)
    dedupe_validation = validate_invoice_total_deduplication(raw_orders_df)

    print_section("Raw Files")
    print(f"Orders source:  {orders_source}")
    print(
        "Credits source: "
        f"{credits_source if credits_source else 'Not found - credits preview will be empty'}"
    )
    if is_remote_source(orders_source):
        print("Orders remote source loaded successfully.")
    else:
        print("Orders local source loaded successfully.")
    if credits_source:
        if is_remote_source(credits_source):
            print("Credits remote source loaded successfully.")
        else:
            print("Credits local source loaded successfully.")
    print(f"Raw orders row count:  {len(raw_orders_df):,}")
    print(f"Raw credits row count: {len(raw_credits_df):,}")

    print_section("Model Table Counts")
    print(f"Invoices rows: {len(invoices_df):,}")
    print(f"Orders rows:   {len(orders_df):,}")
    print(f"Products rows: {len(products_df):,}")
    print(f"Credits rows:  {len(credits_df):,}")

    print_table_preview("Invoices Table", invoices_df)
    print_table_preview("Orders Table", orders_df)
    print_table_preview("Products Table", products_df)
    print_table_preview("Credits Table", credits_df)

    print_section("Key Validations")
    print(f"Unique invoices found in raw orders: {orders_df['invoice_no'].nunique():,}")
    print(f"Invoice rows in invoices table:     {len(invoices_df):,}")
    print(f"Total gross from invoices table:    {invoices_df['gross_total_eur'].sum():,.2f}")
    print(f"Total net from invoices table:      {invoices_df['net_total_eur'].sum():,.2f}")
    print(f"Total credits recovered:            {safe_credit_total(credits_df):,.2f}")
    print(f"Total products in products table:   {len(products_df):,}")
    print(
        "Invoice dedupe check removed overcount: "
        f"{dedupe_validation['overcount_removed_gross_total_eur']:,.2f} gross"
    )

    print_dataframe_sample("Monthly Invoice Summary", monthly_invoice_summary)
    print_dataframe_sample("Issue Summary", issue_summary)
    print_dataframe_sample("Top Product Frequency Summary", top_product_frequency, row_limit=args.top_products)


if __name__ == "__main__":
    main()
