import argparse
import re
from pathlib import Path

from src.evaluation.common import load_jsonl, run_system, save_json, setup
from src.evaluation.metrics import jaccard, rank_of, share
from src.retrieval.hybrid import make_hybrid_retriever
from src.settings import GOLD_SET_PATH, LAB5_RESULTS_DIR, PARAPHRASE_SET_PATH

K = 5

# Метаморфні відношення (Chen et al., 1998):
# MR1 - результат Recall@5 не змінюється, якщо запит перефразувати;
# MR2 - множини цитованих чанків для перефразованих запитів перетинаються;
# MR3 - видача пошуку не змінюється від регістру, пунктуації та зайвих пробілів.


def normalize_surface(query: str) -> str:
    # змінюється лише форма запиту, зміст той самий
    return "  ".join(re.sub(r"[^\w\s]", " ", query).upper().split())


def mr1_mr2(items: list[dict], retriever, generate: bool) -> dict:
    pairs = []
    for item in items:
        queries = [item["query"], *item["paraphrases"]]
        if generate:
            runs = [run_system(q, retriever, K) for q in queries]
            docs = [r["source_doc_ids"] for r in runs]
        else:
            runs = [None] * len(queries)
            docs = [list(dict.fromkeys(h.doc_id for h in retriever.search(q, K))) for q in queries]
        hits = [rank_of(d, item["doc_ids"]) is not None for d in docs]
        for i, q in enumerate(item["paraphrases"], 1):
            pair = {"id": item["id"], "original": item["query"], "paraphrase": q,
                    "hit_original": hits[0], "hit_paraphrase": hits[i],
                    "mr1_holds": hits[0] == hits[i],
                    "retrieval_jaccard": round(jaccard(docs[0], docs[i]), 4)}
            if generate:
                pair.update({
                    "status_original": runs[0]["status"], "status_paraphrase": runs[i]["status"],
                    "chosen_original": runs[0]["chosen_titles"], "chosen_paraphrase": runs[i]["chosen_titles"],
                    "cited_original": runs[0]["cited_chunk_ids"], "cited_paraphrase": runs[i]["cited_chunk_ids"],
                    "cited_jaccard": round(jaccard(runs[0]["cited_chunk_ids"], runs[i]["cited_chunk_ids"]), 4),
                    "books_jaccard": round(jaccard(runs[0]["chosen_doc_ids"], runs[i]["chosen_doc_ids"]), 4),
                })
            pairs.append(pair)
    originals = {p["id"]: p["hit_original"] for p in pairs}
    summary = {
        "pairs": len(pairs),
        "recall@5_original": share(list(originals.values())),
        "recall@5_paraphrased": share([p["hit_paraphrase"] for p in pairs]),
        "mr1_invariance": share([p["mr1_holds"] for p in pairs]),
        "mean_retrieval_jaccard": round(sum(p["retrieval_jaccard"] for p in pairs) / len(pairs), 4),
    }
    if generate:
        summary.update({
            "mean_cited_jaccard": round(sum(p["cited_jaccard"] for p in pairs) / len(pairs), 4),
            "cited_overlap_nonzero": share([p["cited_jaccard"] > 0 for p in pairs]),
            "mean_books_jaccard": round(sum(p["books_jaccard"] for p in pairs) / len(pairs), 4),
            "same_top1": share([bool(p["chosen_original"]) and p["chosen_original"][:1] == p["chosen_paraphrase"][:1]
                                for p in pairs]),
        })
    return {"summary": summary, "pairs": pairs}


def mr3(gold: list[dict], retriever) -> dict:
    rows = []
    for item in gold:
        if item["expected"] != "found":
            continue
        variant = normalize_surface(item["query"])
        a = list(dict.fromkeys(h.doc_id for h in retriever.search(item["query"], K)))
        b = list(dict.fromkeys(h.doc_id for h in retriever.search(variant, K)))
        rows.append({"id": item["id"], "variant": variant, "same_list": a == b, "same_set": set(a) == set(b),
                     "jaccard": round(jaccard(a, b), 4),
                     "hit_original": rank_of(a, item["doc_ids"]) is not None,
                     "hit_variant": rank_of(b, item["doc_ids"]) is not None})
    summary = {
        "queries": len(rows),
        "same_order": share([r["same_list"] for r in rows]),
        "same_set": share([r["same_set"] for r in rows]),
        "mean_jaccard": round(sum(r["jaccard"] for r in rows) / len(rows), 4),
        "recall_invariance": share([r["hit_original"] == r["hit_variant"] for r in rows]),
    }
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Метаморфні тести RAG-системи")
    ap.add_argument("--paraphrases", type=Path, default=PARAPHRASE_SET_PATH)
    ap.add_argument("--gold", type=Path, default=GOLD_SET_PATH)
    ap.add_argument("--no-generation", action="store_true", help="MR2 потребує моделі; без неї лише MR1 і MR3")
    ap.add_argument("--out", type=Path, default=LAB5_RESULTS_DIR / "metamorphic.json")
    a = ap.parse_args()
    setup()
    retriever = make_hybrid_retriever()
    para = mr1_mr2(load_jsonl(a.paraphrases), retriever, not a.no_generation)
    surface = mr3(load_jsonl(a.gold), retriever)

    print("MR1/MR2: перефразування запиту")
    print(f"{'id':<4} {'ориг':>4} {'пераф':>5} {'J пошук':>7} {'J цитати':>8}  обрано (оригінал / перефразування)")
    for p in para["pairs"]:
        cj = f"{p['cited_jaccard']:.2f}" if "cited_jaccard" in p else "-"
        chosen = (f"{', '.join(p['chosen_original'])[:30] or '-'} / {', '.join(p['chosen_paraphrase'])[:30] or '-'}"
                  if "chosen_original" in p else "")
        print(f"{p['id']:<4} {'так' if p['hit_original'] else 'ні':>4} {'так' if p['hit_paraphrase'] else 'ні':>5} "
              f"{p['retrieval_jaccard']:>7.2f} {cj:>8}  {chosen}")
    s = para["summary"]
    print(f"\nMR1. Recall@5: оригінали {s['recall@5_original']:.4f}, перефразування {s['recall@5_paraphrased']:.4f}; "
          f"відношення виконується для {s['mr1_invariance']:.4f} пар ({s['pairs']} пар)")
    print(f"     Середній Жаккар видачі пошуку: {s['mean_retrieval_jaccard']:.4f}")
    if "mean_cited_jaccard" in s:
        print(f"MR2. Середній Жаккар цитованих чанків: {s['mean_cited_jaccard']:.4f}, "
              f"ненульовий перетин у {s['cited_overlap_nonzero']:.4f} пар; "
              f"Жаккар обраних книжок {s['mean_books_jaccard']:.4f}; та сама перша книжка {s['same_top1']:.4f}")
    t = surface["summary"]
    print(f"MR3. Регістр, пунктуація, пробіли ({t['queries']} запитів): той самий порядок {t['same_order']:.4f}, "
          f"та сама множина {t['same_set']:.4f}, середній Жаккар {t['mean_jaccard']:.4f}, "
          f"Recall@5 не змінився для {t['recall_invariance']:.4f}")
    save_json({"mr1_mr2": para, "mr3": surface}, a.out)
    print(f"Результати збережено у {a.out}")
