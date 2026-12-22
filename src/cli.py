from .search import search


def run_query(query):
    results, qf = search(query, top_k=3)
    print(f"\nЗапрос: {query}")
    print(f"Извлечено: {qf}")
    print("-" * 80)
    for i, r in enumerate(results, 1):
        print(f"[{i}] score={r['score']*100:.1f}%  cosine={r['cosine']*100:.1f}%  penalty={r['penalty']:.2f}")
        print(f"    {r['replacement'][:220]}")
        print(f"    Причины: {'; '.join(r['reasons']) or '—'}")
        print()