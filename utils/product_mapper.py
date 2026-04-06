from __future__ import annotations

import re
from typing import Iterable

import pandas as pd


STANDARD_PRODUCTS = [
    "Skinless chicken thigh",
    "Skinless chicken breast",
    "Chicken drumstick without skin",
    "Chicken thigh 3 parts",
]


PRODUCT_MASTER = {
    "Skinless chicken thigh": {
        "product_id": "prod_skinless_chicken_thigh",
        "product_category": "Poultry",
        "unit": "kg",
    },
    "Skinless chicken breast": {
        "product_id": "prod_skinless_chicken_breast",
        "product_category": "Poultry",
        "unit": "kg",
    },
    "Chicken drumstick without skin": {
        "product_id": "prod_chicken_drumstick_without_skin",
        "product_category": "Poultry",
        "unit": "kg",
    },
    "Chicken thigh 3 parts": {
        "product_id": "prod_chicken_thigh_3_parts",
        "product_category": "Poultry",
        "unit": "kg",
    },
}


STANDARD_PRODUCT_ALIASES = {
    "Skinless chicken thigh": [
        "skinless chicken thigh",
        "chicken thigh skinless",
        "chicken thigh without skin",
        "skinless deboned chicken thigh",
        "skinless thigh",
        "haehnchenkeule",
        "hahnchenkeule",
        "haehnchenkeule ohne haut",
        "hahnchenkeule ohne haut",
        "haehnchenoberschenkel ohne haut",
        "hahnchenoberschenkel ohne haut",
        "haehnchen oberkeule ohne haut",
        "hahnchen oberkeule ohne haut",
        "haehnchenoberschenkel skinless",
        "hahnchenoberschenkel skinless",
        "haehnchenoberschenkel filet ohne haut",
        "huhnchenoberschenkel ohne haut",
        "keule ohne haut",
        "oberkeule ohne haut",
        "oberschenkel ohne haut",
    ],
    "Skinless chicken breast": [
        "skinless chicken breast",
        "chicken breast skinless",
        "chicken breast without skin",
        "skinless chicken fillet",
        "skinless chicken breast fillet",
        "skinless breast fillet",
        "haehnchenbrust ohne haut",
        "hahnchenbrust ohne haut",
        "haehnchenbrust",
        "hahnchenbrust",
        "haehnchenbrust vac",
        "hahnchenbrust vac",
        "haehnchenbrustfilet ohne haut",
        "hahnchenbrustfilet ohne haut",
        "brustfilet ohne haut",
        "huhnchenbrust ohne haut",
        "boneless chicken",
        "bonless chicken",
    ],
    "Chicken drumstick without skin": [
        "chicken drumstick without skin",
        "skinless chicken drumstick",
        "chicken drumstick skinless",
        "drumstick without skin",
        "chicken drumsticks without skin",
        "skinless chicken legs drumsticks",
        "skinless chicken legs",
        "haehnchenunterkeule ohne haut",
        "hahnchenunterkeule ohne haut",
        "haehnchen unterkeule ohne haut",
        "hahnchen unterkeule ohne haut",
        "unterkeule ohne haut",
    ],
    "Chicken thigh 3 parts": [
        "chicken thigh 3 parts",
        "chicken thigh 3 part",
        "chicken thigh 3 piece",
        "chicken thigh 3 pieces",
        "chicken thigh 3 pcs",
        "3 part chicken thigh",
        "3 parts chicken thigh",
        "3 piece chicken thigh",
        "3 pieces chicken thigh",
        "haehnchenkeule 3 teile",
        "hahnchenkeule 3 teile",
        "haehnchenkeule 3 teilig",
        "hahnchenkeule 3 teilig",
        "haehnchenschenkel 3 teile",
        "hahnchenschenkel 3 teile",
        "oberkeule 3 teile",
        "oberschenkel 3 teile",
    ],
}


def _normalize_text(value: object) -> str:
    text = str(value or "").casefold().strip()
    text = (
        text.replace("ä", "ae")
        .replace("ö", "oe")
        .replace("ü", "ue")
        .replace("ß", "ss")
        .replace("&", " and ")
    )
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


_ALIAS_LOOKUP = {
    _normalize_text(alias): standard_name
    for standard_name, aliases in STANDARD_PRODUCT_ALIASES.items()
    for alias in aliases
}


def _contains_any(text: str, phrases: Iterable[str]) -> bool:
    return any(phrase in text for phrase in phrases)


def standardize_product_name(product_name: object) -> str | pd.NA:
    if pd.isna(product_name):
        return pd.NA

    normalized = _normalize_text(product_name)
    if not normalized:
        return pd.NA

    exact_match = _ALIAS_LOOKUP.get(normalized)
    if exact_match:
        return exact_match

    skinless_markers = ("skinless", "without skin", "ohne haut")

    if _contains_any(normalized, ("3 part", "3 parts", "3 piece", "3 pieces", "3 pcs", "3 teile", "3 teilig")) and _contains_any(
        normalized,
        ("thigh", "keule", "schenkel", "oberkeule", "oberschenkel"),
    ):
        return "Chicken thigh 3 parts"

    if _contains_any(normalized, ("breast", "brust", "brustfilet", "fillet")) and (
        _contains_any(normalized, skinless_markers)
        or _contains_any(normalized, ("vac", "vacuum", "boneless"))
        or normalized in {"haehnchenbrust", "hahnchenbrust"}
    ):
        return "Skinless chicken breast"

    if _contains_any(normalized, ("drumstick", "unterkeule", "lower leg")) and _contains_any(
        normalized,
        skinless_markers + ("drumsticks",),
    ):
        return "Chicken drumstick without skin"

    if _contains_any(normalized, ("thigh", "keule", "oberkeule", "oberschenkel")) and _contains_any(
        normalized,
        skinless_markers,
    ):
        return "Skinless chicken thigh"

    return pd.NA


def standardize_product_series(series: pd.Series) -> pd.Series:
    return series.apply(standardize_product_name)
