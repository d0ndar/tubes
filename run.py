import argparse
import pandas as pd
from src.config import QUERIES_CSV, MANUAL_CSV
from src.data import load_raw, build_catalog, split_queries
from src.search import build_and_save_index, search
from src.eval import run_eval
from src.cli import run_query


def cmd_build():
    raw = load_raw()
    cat = build_catalog(raw)
    qdf = split_queries(raw)
    qdf.to_csv(QUERIES_CSV, index=False)
    build_and_save_index(cat)
    print(f"Запросов: {len(qdf)}, каталог: {len(cat)}")
    print(qdf["split"].value_counts().to_string())
    print(f"Сохраено: {QUERIES_CSV}, каталог и эмбеддинги в artifacts/")


def cmd_eval():
    m = run_eval()
    for s in m["splits"]:
        print(s)
    print(f"\nМетрики: artifacts/metrics.json")


def cmd_query(text):
    run_query(text)



def cmd_manual_export():
    qdf = pd.read_csv(QUERIES_CSV)
    sub = qdf[qdf["split"] == "test"].sample(n=min(100, (qdf["split"] == "test").sum()),
                                             random_state=42)
    rows = []
    from src.features import extract_features
    for _, r in sub.iterrows():
        f = extract_features(r["query"])
        rows.append({
            "query": r["query"],
            "ground_truth": r["ground_truth"],
            "extracted_type": f["type"],
            "extracted_diameter": f["diameter"],
            "extracted_thickness": f["thickness"],
            "extracted_steel": f["steel"],
            "extracted_standard": f["standard"],
            "manual_ok": "",  # заполнить 1/0 вручную
        })
    pd.DataFrame(rows).to_csv(MANUAL_CSV, index=False)
    print(f"Выгружено {len(rows)} примеров в {MANUAL_CSV}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "eval", "query", "manual-export"])
    ap.add_argument("text", nargs="?", default=None)
    a = ap.parse_args()
    {"build": cmd_build, "eval": cmd_eval,
     "manual-export": cmd_manual_export}.get(a.cmd, lambda: cmd_query(a.text))()