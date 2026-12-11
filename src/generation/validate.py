import json
from dataclasses import dataclass, field
from typing import Any, Sequence

from src.generation.prompt import Source
from src.settings import GENERATION_MAX_BOOKS

RESULTS = ("found", "no_relevant", "too_vague")


@dataclass
class Choice:
    rank: int  # місце у відповіді моделі, 1 = найкращий збіг
    source: Source


@dataclass
class Validation:
    choices: list[Choice] = field(default_factory=list)
    result: str = ""
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def same_title(a: str, b: str) -> bool:
    return " ".join(a.split()).casefold() == " ".join(b.split()).casefold()


def validate(text: str, sources: Sequence[Source]) -> Validation:
    try:
        data: Any = json.loads(text)
    except json.JSONDecodeError as e:
        return Validation(errors=[f"the answer is not valid JSON: {e.msg}"])
    if not isinstance(data, dict) or not isinstance(data.get("books"), list):
        return Validation(errors=['the answer must be an object with the list "books"'])
    items = data["books"]
    errors: list[str] = []
    result = data.get("result")
    if result not in RESULTS:
        errors.append(f'"result" must be one of {list(RESULTS)}, got {result!r}')
    elif result == "found" and not items:
        errors.append('"result" is "found", but "books" is empty')
    elif result != "found" and items:
        errors.append(f'"result" is "{result}", so "books" must be []')
    if len(items) > GENERATION_MAX_BOOKS:
        errors.append(f"too many books: {len(items)}, the limit is {GENERATION_MAX_BOOKS}")
    by_number = {s.number: s for s in sources}
    choices: list[Choice] = []
    for i, item in enumerate(items):
        where = f"books[{i}]"
        if (not isinstance(item, dict) or not isinstance(item.get("source"), int) or isinstance(item.get("source"), bool)
                or not isinstance(item.get("title"), str)):
            errors.append(f'{where} must have an integer "source" and a string "title"')
            continue
        source = by_number.get(item["source"])
        if source is None:
            errors.append(f"{where}: source {item['source']} is not among the sources {sorted(by_number)}")
            continue
        title = str(source.chunks[0].metadata.get("title", ""))
        if not same_title(item["title"], title):
            errors.append(f'{where}: source [{item["source"]}] is "{title}", got "{item["title"]}"')
            continue
        if any(c.source.number == source.number for c in choices):
            errors.append(f"{where}: source [{source.number}] is used more than once")
            continue
        choices.append(Choice(len(choices) + 1, source))
    return Validation(choices, result or "", errors)
