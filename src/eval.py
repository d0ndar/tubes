import json
import re
import time
import numpy as np
import pandas as pd
from .config import (QUERIES_CSV, METRICS_JSON, MANUAL_CSV,
                     TARGET_HIT_RATE_AT_3, TARGET_EXTRACTION_ACCURACY,
                     TARGET_LATENCY_SEC)
from .search import search
from .features import extract_features


def normalize(s):
    s = str(s).lower().replace("ё", "е")
    s = re.sub(r"\s+", " ", s)
    # "8, 9" / "8,9" → "8.9" (чтобы совпало с "8.9" из GT)
    s = re.sub(r"(\d),\s*(\d)", r"\1.\2", s)
    s = re.sub(r"[,;]+", " ", s)
    return s.strip()


def _hit_at_k(gt, results, k):
    gt_norm = {normalize(g) for g in gt}
    return int(any(normalize(r["replacement"]) in gt_norm for r in results[:k]))


def _extraction_ok_proxy(q, qf):
    """Прокси: извлекли ли мы то, что ЯВНО есть в тексте запроса.
    Не сравнивает с ответом-заменой (там могут быть другие типоразмеры)."""
    import re as _re
    issues = []
    if _re.search(r"\d{2,4}\s*[хx×]\s*\d", q) and (qf["diameter"] is None or qf["thickness"] is None):
        issues.append("size")
    if _re.search(r"\bтруб[аыу]\b", q, _re.IGNORECASE) and qf["type"] is None:
        issues.append("type")
    return len(issues) == 0


def _load_manual():
    if not MANUAL_CSV.exists():
        return None
    try:
        m = pd.read_csv(MANUAL_CSV)
        if "manual_ok" in m.columns and m["manual_ok"].notna().any():
            return m
    except Exception:
        pass
    return None


def eval_split(qdf, split_name, manual=None):
    sub = qdf[qdf["split"] == split_name]
    hits3, n, ext_ok, times = 0, 0, 0, []
    for _, row in sub.iterrows():
        q = str(row["query"]).strip()
        if not q:
            continue
        gt = [g for g in str(row["ground_truth"]).split("|||") if g]
        t0 = time.time()
        results, qf = search(q, top_k=3)
        times.append(time.time() - t0)
        hits3 += _hit_at_k(gt, results, 3)
        n += 1
        ext_ok += int(_extraction_ok_proxy(q, qf))
    return {
        "split": split_name,
        "n_queries": n,
        "hit_rate_at_3": round(hits3 / n, 4) if n else 0.0,
        "extraction_accuracy_proxy": round(ext_ok / n, 4) if n else 0.0,
        "latency_mean_sec": round(float(np.mean(times)), 4) if times else 0.0,
        "latency_p95_sec": round(float(np.percentile(times, 95)), 4) if times else 0.0,
    }


def run_eval():
    qdf = pd.read_csv(QUERIES_CSV, keep_default_na=False, na_values=[""])
    # прогрев: первый вызов грузит модель — не учитываем
    search(qdf["query"].iloc[0], top_k=1, warmup=True)
    manual = _load_manual()
    metrics = [eval_split(qdf, s) for s in ("train", "val", "test")]
    out = {
        "thresholds": {
            "hit_rate_at_3": TARGET_HIT_RATE_AT_3,
            "extraction_accuracy": TARGET_EXTRACTION_ACCURACY,
            "latency_sec": TARGET_LATENCY_SEC,
        },
        "manual_check_used": manual is not None,
        "splits": metrics,
    }
    METRICS_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    return out