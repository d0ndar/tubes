import re
import pandas as pd
from sklearn.model_selection import train_test_split
from .config import (XLSX_FILES, SHEETS, RANDOM_SEED,
                     SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST)
from .features import extract_type

OR_SEP = re.compile(r"\bили\b", re.IGNORECASE)
GLUED_RE = re.compile(r"(?<=[\d.])\s*(?=[Тт]руб)", re.IGNORECASE)
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")


def clean_text(s):
    if not isinstance(s, str):
        return ""
    s = s.replace("ё", "е").replace("Ё", "Е")
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r"(,\s*)+", ", ", s)
    return s.strip(" ,;")


def split_variants(text):
    if not isinstance(text, str):
        return []
    parts = OR_SEP.split(text)
    out = []
    for p in parts:
        p = re.sub(r"\bили\s+эквивалент\b", "", p, flags=re.IGNORECASE)
        p = re.sub(r"\bэквивалент\b", "", p, flags=re.IGNORECASE)
        # склеенные: "ТУ 14-3Р-167-2019Труба бесшовная..." → split
        for p2 in GLUED_RE.split(p):
            p2 = clean_text(p2)
            if p2 and p2.lower() not in ("эквивалент",):
                out.append(p2)
    seen, res = set(), []
    for x in out:
        k = x.lower()
        if k not in seen:
            seen.add(k)
            res.append(x)
    return res


def load_raw():
    rows = []
    for f in XLSX_FILES:
        xl = pd.ExcelFile(f)
        for s in xl.sheet_names:
            if s not in SHEETS:
                continue
            df = pd.read_excel(f, sheet_name=s)
            q = next((c for c in df.columns if "полное" in str(c).lower()), None)
            r = next((c for c in df.columns if "замен" in str(c).lower()), None)
            if not q or not r:
                continue
            for _, row in df.iterrows():
                if pd.isna(row[q]):
                    continue
                qtext = clean_text(str(row[q]))
                if not qtext or qtext.lower() in ("nan", "none"):
                    continue
                if DATE_RE.match(qtext):
                    continue
                variants = split_variants(str(row[r]))
                if not variants:
                    continue
                rows.append({"query": qtext, "variants": variants, "sheet": s})
    return pd.DataFrame(rows)


def build_catalog(raw_df):
    rows = [{"replacement": v, "sheet": r["sheet"]}
            for _, r in raw_df.iterrows() for v in r["variants"]]
    return pd.DataFrame(rows).drop_duplicates(subset=["replacement"]).reset_index(drop=True)


def split_queries(raw_df):
    gt_map = raw_df.groupby("query")["variants"].apply(
        lambda lst: sorted({v for vs in lst for v in vs}))
    sheet_map = raw_df.groupby("query")["sheet"].agg(lambda s: s.mode().iloc[0])
    qdf = pd.DataFrame({
        "query": gt_map.index,
        "ground_truth": ["|||".join(v) for v in gt_map.values],
        "sheet": sheet_map.values,
    })
    qdf["type"] = qdf["query"].map(extract_type).fillna("other")

    q_arr = qdf["query"].to_numpy(dtype=object)
    s_arr = qdf["sheet"].to_numpy(dtype=object)
    train_q, temp_q = train_test_split(
        q_arr, test_size=SPLIT_VAL + SPLIT_TEST,
        random_state=RANDOM_SEED, stratify=s_arr)
    temp_df = qdf.set_index("query").loc[temp_q]
    val_q, test_q = train_test_split(
        temp_df.index.to_numpy(dtype=object),
        test_size=SPLIT_TEST / (SPLIT_VAL + SPLIT_TEST),
        random_state=RANDOM_SEED,
        stratify=temp_df["sheet"].to_numpy(dtype=object))

    out = []
    for name, idx in [("train", train_q), ("val", val_q), ("test", test_q)]:
        d = qdf.set_index("query").loc[idx].reset_index()
        d["split"] = name
        out.append(d)
    return pd.concat(out, ignore_index=True)