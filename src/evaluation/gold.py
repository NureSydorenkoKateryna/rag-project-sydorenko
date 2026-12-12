import argparse
from pathlib import Path

from src.evaluation.common import load_jsonl, run_system, save_json, setup
from src.evaluation.metrics import REFUSALS, share
from src.retrieval.hybrid import make_hybrid_retriever
from src.settings import GOLD_SET_PATH, LAB5_RESULTS_DIR

K = 5  # гібридний пошук повертає 5 книжок, саме їх отримує модель


def evaluate_item(item: dict, retriever) -> dict:
    run = run_system(item["query"], retriever, K)
    row = {"id": item["id"], "type": item["type"], "query": item["query"],
           "expected": ", ".join(item["titles"]) or "відмова",
           "got": ", ".join(run["chosen_titles"]) or f"відмова ({run['status']})",
           "status": run["status"], "cited_chunk_ids": run["cited_chunk_ids"]}
    if item["expected"] == "found":
        # Recall@5: очікувана книжка є серед 5 книжок гібридного пошуку
        row["in_top5"] = any(d in run["source_doc_ids"] for d in item["doc_ids"])
        # чи цитує відповідь хоча б один чанк, за яким складено запит
        row["cites_expected"] = bool(set(item["chunk_ids"]) & set(run["cited_chunk_ids"]))
    else:
        row["refused"] = run["status"] in REFUSALS
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Оцінювання RAG-системи на золотому наборі")
    ap.add_argument("--gold", type=Path, default=GOLD_SET_PATH)
    ap.add_argument("--out", type=Path, default=LAB5_RESULTS_DIR / "gold.json")
    a = ap.parse_args()
    setup()
    retriever = make_hybrid_retriever()
    rows = []
    for item in load_jsonl(a.gold):
        r = evaluate_item(item, retriever)
        rows.append(r)
        print(f"{r['id']} [{r['type']}] {r['query']}\n    очікувано: {r['expected']}\n    отримано:  {r['got']}", flush=True)

    pos = [r for r in rows if "in_top5" in r]
    neg = [r for r in rows if "refused" in r]
    summary = {
        "recall@5": share([r["in_top5"] for r in pos]),
        "cites_expected": share([r["cites_expected"] for r in pos]),
        "correct_refusals": share([r["refused"] for r in neg]),
        "positive": len(pos), "negative": len(neg),
    }
    print(f"\nRecall@5 (гібридний пошук): {summary['recall@5']:.4f} "
          f"({sum(r['in_top5'] for r in pos)}/{len(pos)})")
    print(f"Відповідь цитує чанк, за яким складено запит: {summary['cites_expected']:.4f} "
          f"({sum(r['cites_expected'] for r in pos)}/{len(pos)})")
    print(f"Коректні відмови на негативних запитах: {summary['correct_refusals']:.4f} "
          f"({sum(r['refused'] for r in neg)}/{len(neg)})")
    save_json({"summary": summary, "per_query": rows}, a.out)
