"""
cleaning.py — parse and validate RNA melting CSV data.

Expected format:
  Column 0 : Temperature (°C)
  Column 1+: Absorbance or fluorescence signal (one per sample)

Samples measured at other temperatures follow a further column named
``temperature`` (any case): every signal column belongs to the nearest
temperature column to its left.

  temperature, A1, A2, temperature, B1, B2, B3

The blocks are stacked: every row of a block keeps its temperature and its
readings, with NaN in the columns of the other blocks. Each curve drops its
NaN points when analysed, so it gets exactly its own (temperature, signal)
pairs.
"""

import re

import pandas as pd


# A header naming a temperature column. pandas renames repeated headers
# "temperature", "temperature.1", ...
_TEMP_HEADER = re.compile(r"^\s*temperature(\.\d+)?\s*$", re.IGNORECASE)


def _signal_name(c, i: int) -> str:
    """Column name of signal column i (1-based), or signal_i for a blank header."""
    return f"signal_{i}" if str(c).startswith("Unnamed") or str(c).strip() == "" else str(c)


def _blocks(columns) -> list:
    """[(temperature column, [signal columns])]. Column 0 is a temperature
    column whatever its header, and each later column named ``temperature``
    starts a new block."""
    blocks = []
    for i, c in enumerate(columns):
        if i == 0 or _TEMP_HEADER.match(str(c)):
            blocks.append((c, []))
        else:
            blocks[-1][1].append(c)
    return blocks


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """One ``temperature`` column (sorted ascending) plus one column per
    sample, from a CSV with one or more temperature blocks."""
    df = df.copy()

    # Drop rows that are entirely NaN
    df = df.dropna(how="all")

    # Coerce all columns to numeric (non-parseable → NaN)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    blocks = _blocks(df.columns)
    # pandas renames a repeated header "A" to "A.1": two samples with one name
    names_in = [str(c) for c in df.columns]
    repeated = sorted({m.group(1) for c in names_in[1:] if not _TEMP_HEADER.match(c)
                       for m in [re.match(r"^(.*)\.\d+$", c)] if m and m.group(1) in names_in})
    if repeated:
        raise ValueError(f"sample column name(s) {repeated} appear more than once")
    if len(blocks) == 1:
        # Drop rows where temperature is missing
        df = df.dropna(subset=[df.columns[0]])

        # Sort by temperature ascending
        df = df.sort_values(df.columns[0]).reset_index(drop=True)

        # Rename columns for clarity
        cols = [df.columns[0]] + list(df.columns[1:])
        rename = {cols[0]: "temperature"}
        for i, c in enumerate(cols[1:], 1):
            rename[c] = _signal_name(c, i)
        return df.rename(columns=rename)

    parts, names, i = [], [], 0
    for T_col, sig_cols in blocks:
        if not sig_cols:
            raise ValueError(f"temperature column {T_col!r} has no sample columns after it")
        rename = {T_col: "temperature"}
        for c in sig_cols:
            i += 1
            rename[c] = _signal_name(c, i)
        dup = sorted(set(names) & set(rename[c] for c in sig_cols))
        if dup:
            raise ValueError(f"sample column name(s) {dup} appear in more than one block")
        names += [rename[c] for c in sig_cols]
        parts.append(df[[T_col] + sig_cols].rename(columns=rename)
                     .dropna(subset=["temperature"]))
    return (pd.concat(parts, ignore_index=True)
            .sort_values("temperature", kind="stable").reset_index(drop=True))


def get_signal_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c != "temperature"]
