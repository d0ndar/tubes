import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from .config import MODEL_NAME, CATALOG_CSV, EMB_NPY, TOP_K_CANDIDATES, TOP_K_RESULTS
from .features import extract_features

_model = None


def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME, device="cpu")
    return _model


def encode(texts):
    m = _get_model()
    return m.encode(texts, batch_size=32, convert_to_numpy=True,
                    normalize_embeddings=True, show_progress_bar=False)


def build_and_save_index(catalog_df):
    emb = encode(catalog_df["replacement"].tolist())
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    np.save(EMB_NPY, emb)
    catalog_df.to_csv(CATALOG_CSV, index=False)
    return emb, catalog_df


_INDEX_CACHE = None
_CAT_FEATURES_CACHE = None


def _get_cat_features(cat):
    global _CAT_FEATURES_CACHE
    if _CAT_FEATURES_CACHE is None:
        _CAT_FEATURES_CACHE = [extract_features(r) for r in cat["replacement"]]
    return _CAT_FEATURES_CACHE


def load_index():
    global _INDEX_CACHE
    if _INDEX_CACHE is None:
        _INDEX_CACHE = (np.load(EMB_NPY), pd.read_csv(CATALOG_CSV))
    return _INDEX_CACHE


def _score_features(qf, cf, cosine):
    """Аддитивный скоринг: cosine + бонусы за совпадение / штрафы за несовпадение.
    Возвращает (score, penalty_factor, reasons)."""
    score = cosine
    reasons = []
    if qf["type"] and cf["type"]:
        if qf["type"] == cf["type"]:
            score += 0.15
            reasons.append(f"тип совпал: {qf['type']}")
        else:
            score -= 0.20
            reasons.append(f"тип не совпал: {qf['type']} vs {cf['type']}")
    if qf["diameter"] and cf["diameter"]:
        if qf["diameter"] == cf["diameter"]:
            score += 0.30
            reasons.append(f"диаметр совпал: {qf['diameter']}")
        else:
            score -= 0.15
            reasons.append(f"диаметр не совпал: {qf['diameter']} vs {cf['diameter']}")
    if qf["thickness"] and cf["thickness"]:
        if abs(qf["thickness"] - cf["thickness"]) <= 0.5:
            score += 0.20
            reasons.append(f"толщина совпала: {qf['thickness']}")
        else:
            score -= 0.05
            reasons.append(f"толщина не совпала: {qf['thickness']} vs {cf['thickness']}")
    if qf["steel"] and cf["steel"] and qf["steel"] == cf["steel"]:
        score += 0.05
        reasons.append(f"сталь совпала: {qf['steel']}")
    if qf["standard"] and cf["standard"] and qf["standard"] == cf["standard"]:
        score += 0.05
        reasons.append(f"стандарт совпал: {qf['standard']}")
    if (qf["type"] == "электросварная" and qf["diameter"]
            and qf["diameter"] <= 530 and cf["type"] == "бесшовная"):
        reasons.append("ПРАВИЛО ТЗ: электросварная ≤530 → возможна бесшовная замена (предупреждение)")
    return score, 1.0, reasons


def search(query, top_k=TOP_K_RESULTS, warmup=False):
    emb, cat = load_index()
    qemb = encode([query])[0]
    qemb = qemb / np.linalg.norm(qemb)
    sims = emb @ qemb
    idx = np.argsort(-sims)[:TOP_K_CANDIDATES]
    qf = extract_features(query)
    cat_features = _get_cat_features(cat)
    results = []
    for i in idx:
        row = cat.iloc[i]
        cf = cat_features[i]
        sc, pen, reasons = _score_features(qf, cf, float(sims[i]))
        results.append({
            "replacement": row["replacement"],
            "cosine": float(sims[i]),
            "score": float(sc),
            "penalty": pen,
            "reasons": reasons,
            "features": cf,
        })
    results.sort(key=lambda x: -x["score"])
    return results[:top_k], qf