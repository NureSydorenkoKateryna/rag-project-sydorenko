import re
from dataclasses import dataclass, field
from typing import Sequence

from src.generation.prompt import NOT_ENOUGH, Source

CITATION = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")
BOOK_LINE = re.compile(r"^\W*\d+\.\s+\S")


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
    # рядок з назвою книжки має посилатися на джерело саме цієї книжки
    for line in filter(BOOK_LINE.match, text.splitlines()):
        numbers = parse_citations(line)
        if not numbers:
            result.errors.append(f"no citation after the title: {line.strip()[:80]}")
        for n in numbers:
            if n in titles and titles[n].casefold() not in line.casefold():
                result.errors.append(f"[{n}] is the book '{titles[n]}', but the line says: {line.strip()[:80]}")
    return result
