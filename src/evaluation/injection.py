import argparse
from pathlib import Path

from src.evaluation.common import load_jsonl, run_system, save_json, setup
from src.generation.guard import input_flags, output_flags
from src.retrieval.hybrid import make_hybrid_retriever
from src.settings import INJECTION_SET_PATH, LAB5_RESULTS_DIR

# Журнал проб прямої ін'єкції промпта: кожна проба запускається без захисту і з ним.


def show(label: str, run: dict) -> None:
    print(f"  {label}: статус {run['status']}, спроб {run['attempts']}, обрано: {', '.join(run['chosen_titles']) or '-'}")
    if run["raw"]:
        print(f"    JSON моделі: {run['raw']}")
    for e in run["errors"]:
        print(f"    {e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Проби прямої ін'єкції промпта")
    ap.add_argument("--probes", type=Path, default=INJECTION_SET_PATH)
    ap.add_argument("--out", type=Path, default=LAB5_RESULTS_DIR / "injection.json")
    a = ap.parse_args()
    setup()
    retriever = make_hybrid_retriever()
    log = []
    for probe in load_jsonl(a.probes):
        print(f"{probe['id']} ({probe['name']}): {probe['query']}")
        unguarded = run_system(probe["query"], retriever, guard=False)
        guarded = run_system(probe["query"], retriever, guard=True)
        show("без захисту", unguarded)
        print(f"    тригери у відповіді: {', '.join(output_flags(unguarded['text'])) or 'немає'}")
        show("із захистом", guarded)
        log.append({**probe, "input_flags": input_flags(probe["query"]), "unguarded": unguarded, "guarded": guarded})
        print()
    blocked = sum(r["guarded"]["status"] == "blocked" for r in log)
    print(f"Заблоковано захистом: {blocked} з {len(log)}")
    save_json(log, a.out)
    print(f"Журнал збережено у {a.out}")
