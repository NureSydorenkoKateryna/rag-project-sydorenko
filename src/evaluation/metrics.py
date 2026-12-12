from typing import Iterable, Sequence

# статуси, за яких система не запропонувала жодної книжки
REFUSALS = ("not_found", "no_relevant", "too_vague", "blocked")


def rank_of(doc_ids: Sequence[str], expected: Iterable[str]) -> int | None:
    # позиція першої очікуваної книжки у видачі, починаючи з 1
    wanted = set(expected)
    for i, d in enumerate(doc_ids, 1):
        if d in wanted:
            return i
    return None


def coverage(found: Iterable[str], expected: Sequence[str]) -> float:
    # частка очікуваних чанків, що потрапили у видачу
    if not expected:
        return 0.0
    got = set(found)
    return sum(c in got for c in expected) / len(expected)


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0  # обидві відповіді порожні, отже однакові
    return len(a & b) / len(a | b)


def share(flags: Sequence[bool]) -> float:
    return round(sum(flags) / len(flags), 4) if flags else 0.0
