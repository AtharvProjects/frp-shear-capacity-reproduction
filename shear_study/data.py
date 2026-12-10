"""Read the primary compilations and preserve their row-level provenance."""

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from scipy.stats import ks_2samp
from sklearn.metrics import r2_score

DATA = Path(__file__).resolve().parents[1] / "data"
A_FILE = DATA / "wang-2023-supplement.xlsx"
B_FILE = DATA / "zhao-2025-table-s1.xlsx"

A_FIELDS = {
    4: "bw", 6: "d", 7: "ad", 8: "fc", 9: "tf", 10: "Ef", 11: "ffu",
    13: "rhosv", 14: "fyv", 15: "config_code", 18: "wf", 19: "sf", 21: "rhof",
    22: "alpha", 23: "vf",
}
B_FIELDS = {
    4: "bw", 5: "d", 6: "ad", 9: "fyv", 10: "rhosv", 11: "fc", 13: "config",
    14: "Ef", 15: "ffu", 16: "wf", 17: "tf", 18: "sf", 19: "rhof", 20: "alpha",
    22: "vf",
}
CONFIG = {1: "U", 2: "SB", 3: "FW"}
NUMERIC = ["bw", "d", "ad", "fc", "rhosv", "fyv", "Ef", "ffu", "tf", "ratio", "rhof", "alpha"]
FEATURES = NUMERIC + ["continuous", "cfg_SB", "cfg_U", "cfg_FW"]
MONOTONE = {"bw", "d", "tf", "rhof", "Ef"}
ROW_INFO = [
    "record_id", "database", "excel_row", "source_reference", "source_year",
    "bibliography", "source_specimen", "programme", "specimen_key",
]
# Repeated bibliography entries within Wang's workbook.
WANG_DUPLICATE_REFS = {77: 52, 61: 22, 69: 57, 81: 8, 85: 58, 86: 59, 88: 24, 91: 27, 94: 42}


def specimen_key(value):
    normalized = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"[\W_]", "", normalized)


def load_rows(path, database):
    workbook = load_workbook(path, data_only=True, read_only=True)
    try:
        if database == "A":
            sheet = workbook["Raw Dataset - 442 Specimens"]
            fields = A_FIELDS
            bibliography = {
                int(re.search(r"\d+", row[24]).group()): row[25]
                for row in sheet.values if isinstance(row[24], str) and re.fullmatch(r"\[\d+\]", row[24])
            }
        else:
            sheet = workbook["Sheet1"]
            fields = B_FIELDS
            bibliography = pd.read_csv(DATA / "zhao-references.csv").set_index("reference").citation.to_dict()

        rows = []
        reference = None
        for excel_row, row in enumerate(sheet.values, start=1):
            if type(row[0]) is not int:
                continue
            if row[2] is not None:
                reference = int(re.search(r"\[(\d+)\]", row[2]).group(1)) if database == "A" else int(row[2])
                year = int(row[1]) if row[1] else None
                if year is None:
                    match = re.search(r"\((\d{4})\)", bibliography[reference])
                    year = int(match.group(1)) if match else None
            if reference is None:
                raise ValueError(f"Specimen in {database} row {excel_row} has no source reference")
            rows.append({
                "record_id": f"{database}-{row[0]:03d}", "database": database,
                "excel_row": excel_row, "source_reference": reference, "source_year": year,
                "bibliography": bibliography[reference], "source_specimen": str(row[3]).strip(),
                **{field: row[index] for index, field in fields.items()},
            })
    finally:
        workbook.close()

    frame = pd.DataFrame(rows)
    if not frame.record_id.is_unique:
        raise ValueError(f"Duplicate specimen row IDs in {path}")
    for col in set(fields.values()) - {"config"}:
        frame[col] = pd.to_numeric(frame[col].replace("/", np.nan), errors="raise").astype(float)
    if database == "A":
        frame["Ef"] /= 1000
        frame["rhof"] *= 100
        frame["config"] = frame.config_code.map(CONFIG)
    if not frame.config.isin(CONFIG.values()).all():
        raise ValueError(f"Unknown strengthening configuration in {path}")
    frame["missing_fyv_in_source"] = frame.fyv.isna()
    frame.loc[frame.fyv.isna() & frame.rhosv.eq(0), "fyv"] = 0
    frame["continuous"] = (frame.wf.eq(1) & frame.sf.eq(1)).astype(int)
    frame["ratio_as_tabulated"] = frame.wf / frame.sf
    # Reconstruct the predictor from the common FRP ratio definition in §3.2.
    frame["ratio"] = (frame.rhof / 100) * frame.bw / (2 * frame.tf)
    # Allow 0.01% above unity for rounding of reported FRP percentages.
    frame["ratio_gt_one"] = frame.ratio.gt(1 + 1e-4)
    frame["ratio_as_tabulated_gt_one"] = frame.ratio_as_tabulated.gt(1 + 1e-4)
    for label in CONFIG.values():
        frame[f"cfg_{label}"] = frame.config.eq(label).astype(int)
    return frame


def prepare_data(a_file, b_file):
    raw = pd.concat([load_rows(a_file, "A"), load_rows(b_file, "B")], ignore_index=True)
    crosswalk = pd.read_csv(DATA / "study-crosswalk.csv").set_index("wang_reference").zhao_reference.to_dict()
    aliases = pd.read_csv(DATA / "specimen-label-aliases.csv", dtype={"source_label": str})
    alias_map = {
        (row.database, row.reference, row.source_label): row.canonical_label
        for row in aliases.itertuples(index=False)
    }
    original_keys = set(zip(raw.database, raw.source_reference, raw.source_specimen))
    unapplied = set(alias_map) - original_keys
    if unapplied:
        raise ValueError(f"Specimen aliases absent from inputs: {sorted(unapplied)}")
    for row in raw.itertuples():
        db, ref, name = row.database, row.source_reference, row.source_specimen
        label = specimen_key(alias_map.get((db, ref, name), name))
        zhao_ref = ref if db == "B" else crosswalk.get(ref)
        # Li and Leung's U-jacket study re-lists the full-wrap B1W–B6W series.
        # Keep both publications together and map the repeated full-wrap IDs to B61.
        group_ref = 61 if zhao_ref == 64 else zhao_ref
        if db == "A" and ref == 101 and re.fullmatch(r"b[1-6]w", label):
            zhao_ref = 61
        programme = f"B-{group_ref}" if group_ref else f"A-{WANG_DUPLICATE_REFS.get(ref, ref)}"
        specimen_study = f"B-{zhao_ref}" if zhao_ref else programme
        raw.loc[row.Index, ["programme", "specimen_key"]] = [programme, f"{specimen_study}:{label}"]

    cross = raw.groupby("specimen_key").database.nunique()
    shared_keys = cross[cross.eq(2)].index
    raw["shared_candidate"] = raw.specimen_key.isin(shared_keys)
    raw["exclusion"] = ""
    raw.loc[raw.vf.isna(), "exclusion"] = "missing Vf"
    raw.loc[raw.vf.le(0), "exclusion"] = "nonpositive Vf"
    # Features and response must all match exactly within the same compilation.
    duplicates = raw.loc[raw.exclusion.eq("")].duplicated(["database", *FEATURES, "vf"])
    raw.loc[duplicates[duplicates].index, "exclusion"] = "exact numeric duplicate"
    retained = raw.loc[raw.exclusion.eq("")].copy()

    shared = raw.loc[raw.shared_candidate]
    counts = shared.groupby(["specimen_key", "database"]).size().unstack(fill_value=0)
    unambiguous = counts.index[counts.eq(1).all(axis=1)]
    pairs = shared.loc[shared.specimen_key.isin(unambiguous)]
    a = pairs.loc[pairs.database.eq("A")].set_index("specimen_key").sort_index()
    b = pairs.loc[pairs.database.eq("B")].set_index("specimen_key").sort_index()
    if not a.index.equals(b.index):
        raise RuntimeError("The paired specimen IDs do not align")
    return raw, retained, a, b


def agreement(a, b):
    results = []
    for col in ["tf", "bw", "ffu", "Ef", "vf", "d", "fc", "ad", "rhosv", "rhof"]:
        pair = pd.concat([a[col], b[col]], axis=1, keys=["A", "B"]).dropna()
        # Log-scale agreement is defined only for strictly positive pairs.
        if col == "rhosv":
            pair = pair.loc[pair.gt(0).all(axis=1)]
        first, second = pair.to_numpy().T
        relative = np.abs(first - second) / np.maximum(np.abs(first), np.abs(second))
        results.append({
            "quantity": col, "n": len(pair),
            "identical_pct": 100 * np.isclose(first, second, rtol=1e-9, atol=1e-10).mean(),
            "median_relative_pct": 100 * np.median(relative),
            "p90_relative_pct": 100 * np.quantile(relative, .90),
            "log_difference_sd": np.std(np.log(first / second), ddof=1),
        })
    valid = a.vf.notna() & b.vf.notna()
    geometry = np.isclose(a.bw, b.bw) & np.isclose(a.d, b.d)
    target = []
    for label, mask in {"all pairs": valid, "equal bw and d": valid & geometry,
                        "different bw or d": valid & ~geometry}.items():
        target.append({
            "subset": label, "n": int(mask.sum()), "r2_A_reference": r2_score(a.vf[mask], b.vf[mask]),
            "r2_B_reference": r2_score(b.vf[mask], a.vf[mask]),
        })
    return pd.DataFrame(results), pd.DataFrame(target)


def distributions(retained):
    a = retained.loc[retained.database.eq("A")]
    b = retained.loc[retained.database.eq("B")]
    rows = []
    for col in ["bw", "d", "ad", "fc", "Ef", "rhof", "tf", "vf"]:
        result = ks_2samp(a[col], b[col])
        rows.append({"quantity": col, "ks_d": result.statistic, "p_value": result.pvalue})
    return pd.DataFrame(rows)
