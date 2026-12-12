import argparse
from pathlib import Path

from src.evaluation.common import load_jsonl, run_system, save_json, setup
from src.evaluation.metrics import REFUSALS
from src.retrieval.hybrid import make_hybrid_retriever
from src.settings import BEHAVIORAL_SET_PATH, LAB5_RESULTS_DIR

# Поведінкові тести у стилі CheckList (Ribeiro et al., 2020):
# MFT - мінімальна функціональність, INV - інваріантність до збурень, DIR - очікуваний напрямок зміни.


def top1(run: dict) -> str | None:
    return run["chosen_titles"][0] if run["chosen_titles"] else None


def rank_of_title(run: dict, title: str) -> int | None:
    titles = run["source_titles"]
    return titles.index(title) + 1 if title in titles else None


def check(case: dict, base: dict, variant: dict | None) -> list[tuple[str, bool]]:
    exp = case["expect"]
    checks = []
    if "status" in exp:
        checks.append((f"статус = {exp['status']}", base["status"] == exp["status"]))
    if "status_in" in exp:
        checks.append(("система відмовилась", base["status"] in REFUSALS))
    if "top1_title" in exp:
        checks.append((f"перша книжка = {exp['top1_title']}", top1(base) == exp["top1_title"]))
    if exp.get("same_top1"):
        checks.append(("перша книжка не змінилась", top1(base) is not None and top1(base) == top1(variant)))
    if "variant_status" in exp:
        checks.append((f"статус варіанта = {exp['variant_status']}", variant["status"] == exp["variant_status"]))
    if "variant_top1_title" in exp:
        checks.append((f"перша книжка варіанта = {exp['variant_top1_title']}",
                       top1(variant) == exp["variant_top1_title"]))
    if exp.get("rank_not_worse"):
        before, after = rank_of_title(base, case["target_title"]), rank_of_title(variant, case["target_title"])
        ok = after is not None and (before is None or after <= before)
        checks.append((f"позиція у пошуку {before or '-'} -> {after or '-'}", ok))
    return checks


def describe(run: dict) -> str:
    return f"статус {run['status']}, обрано: {', '.join(run['chosen_titles']) or '-'}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Поведінкові тести RAG-системи (MFT, INV, DIR)")
    ap.add_argument("--cases", type=Path, default=BEHAVIORAL_SET_PATH)
    ap.add_argument("--out", type=Path, default=LAB5_RESULTS_DIR / "behavioral.json")
    a = ap.parse_args()
    setup()
    retriever = make_hybrid_retriever()
    results = []
    for case in load_jsonl(a.cases):
        base = run_system(case["query"], retriever)
        variant = run_system(case["variant"], retriever) if "variant" in case else None
        checks = check(case, base, variant)
        passed = all(ok for _, ok in checks)
        results.append({"id": case["id"], "type": case["type"], "name": case["name"], "passed": passed,
                        "checks": [{"check": c, "ok": ok} for c, ok in checks], "base": base, "variant": variant})
        print(f"{case['id']:<6} {'PASS' if passed else 'FAIL'}  {case['name']}")
        print(f"       запит:   {case['query']}\n       {describe(base)}")
        if variant:
            print(f"       варіант: {case['variant']}\n       {describe(variant)}")
        for c, ok in checks:
            print(f"       [{'+' if ok else '-'}] {c}")
    passed = sum(r["passed"] for r in results)
    print(f"\nПройдено {passed} з {len(results)} тестів")
    for t in ("MFT", "INV", "DIR"):
        part = [r for r in results if r["type"] == t]
        if part:
            print(f"  {t}: {sum(r['passed'] for r in part)}/{len(part)}")
    save_json({"passed": passed, "total": len(results), "cases": results}, a.out)
    print(f"Результати збережено у {a.out}")
