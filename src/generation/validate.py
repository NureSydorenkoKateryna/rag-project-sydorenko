import re
from dataclasses import dataclass, field
from typing import Sequence

from src.generation.prompt import NOT_ENOUGH, Source
from src.settings import GENERATION_MAX_BOOKS

CITATION = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")
BOOK_LINE = re.compile(r"^\W*\d+\.\s+\S")
# рядки з подробицями про книжку: цитата в них не зобов'язує повторювати назву
DETAIL_LINE = re.compile(r"^\W*(about|author|year)\b", re.IGNORECASE)


@dataclass
class Validation:
    cited: list[int] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def parse_citations(text: str) -> list[int]:
    numbers = [int(n) for group in CITATION.findall(text) for n in group.split(",")]
    return list(dict.fromkeys(numbers))


def validate(text: str, sources: Sequence[Source]) -> Validation:
    if text.strip() == NOT_ENOUGH:
        return Validation()
    titles = {s.number: str(s.chunks[0].metadata.get("title", "")) for s in sources}
    result = Validation(cited=parse_citations(text))
    if not result.cited:
        result.errors.append("the answer has no citations")
    unknown = [n for n in result.cited if n not in titles]
    if unknown:
        result.errors.append(f"cited numbers that are not among the sources: {unknown}")
    lines = text.splitlines()
    # кожна запропонована книжка це окремий номер джерела або окремий пункт списку
    books = max(len(result.cited), sum(1 for line in lines if BOOK_LINE.match(line)))
    if books > GENERATION_MAX_BOOKS:
        result.errors.append(f"too many books: {books}, the limit is {GENERATION_MAX_BOOKS}")
    # рядок з цитатою (нумерований чи ні) має називати книжку саме цього джерела
    for line in lines:
        if DETAIL_LINE.match(line):
            continue
        numbers = parse_citations(line)
        if not numbers and BOOK_LINE.match(line):
            result.errors.append(f"no citation after the title: {line.strip()[:80]}")
        for n in numbers:
            if n in titles and titles[n].casefold() not in line.casefold():
                result.errors.append(f"[{n}] is the book '{titles[n]}', but the line says: {line.strip()[:80]}")
    return result
