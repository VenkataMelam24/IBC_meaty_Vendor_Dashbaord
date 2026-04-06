from __future__ import annotations

from io import StringIO
from pathlib import Path
import re

import certifi
import pandas as pd
import requests


REMOTE_CSV_TIMEOUT_SECONDS = 30


def is_remote_csv_source(source: str | Path) -> bool:
    source_text = str(source).strip()
    return source_text.startswith("http://") or source_text.startswith("https://")


def normalize_column_name(name: object) -> str:
    """Convert raw column names into lowercase snake_case."""
    cleaned = str(name).strip().lower()
    cleaned = cleaned.replace("%", " percent ")
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned)
    return re.sub(r"_+", "_", cleaned).strip("_")


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with normalized column names."""
    normalized = df.copy()
    normalized.columns = [normalize_column_name(column) for column in normalized.columns]
    return normalized


def load_remote_csv(url: str, **read_kwargs) -> pd.DataFrame:
    """Fetch a remote published CSV securely and load it into pandas."""
    try:
        response = requests.get(
            url,
            timeout=REMOTE_CSV_TIMEOUT_SECONDS,
            verify=certifi.where(),
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Failed to fetch remote CSV from {url}. "
            "Check that the URL is reachable, published as CSV, and that SSL certificates are valid."
        ) from exc

    response.encoding = response.apparent_encoding or response.encoding or "utf-8"

    return pd.read_csv(StringIO(response.text), **read_kwargs)


def load_table(
    path: str | Path,
    *,
    sheet_name: str | int = 0,
    normalize_columns: bool = True,
    **read_kwargs,
) -> pd.DataFrame:
    """Load a local flat file or a remote published CSV into a DataFrame."""
    if is_remote_csv_source(path):
        dataframe = load_remote_csv(str(path), **read_kwargs)
        return normalize_column_names(dataframe) if normalize_columns else dataframe

    file_path = Path(path)
    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        dataframe = pd.read_csv(file_path, **read_kwargs)
    elif suffix in {".xlsx", ".xls"}:
        dataframe = pd.read_excel(file_path, sheet_name=sheet_name, **read_kwargs)
    elif suffix == ".parquet":
        dataframe = pd.read_parquet(file_path, **read_kwargs)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    return normalize_column_names(dataframe) if normalize_columns else dataframe


def load_orders_data(
    path: str | Path,
    *,
    sheet_name: str | int = 0,
    normalize_columns: bool = True,
    **read_kwargs,
) -> pd.DataFrame:
    return load_table(
        path,
        sheet_name=sheet_name,
        normalize_columns=normalize_columns,
        **read_kwargs,
    )


def load_credits_data(
    path: str | Path,
    *,
    sheet_name: str | int = 0,
    normalize_columns: bool = True,
    **read_kwargs,
) -> pd.DataFrame:
    return load_table(
        path,
        sheet_name=sheet_name,
        normalize_columns=normalize_columns,
        **read_kwargs,
    )
