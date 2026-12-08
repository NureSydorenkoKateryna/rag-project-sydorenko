from dataclasses import dataclass
from typing import Any, Sequence

from src.settings import GENERATION_MAX_BOOKS

NOT_ENOUGH = "I could not find a book that matches your description. Try adding details about the plot, characters or setting."

UNCERTAIN = "I am not sure about the answer: the model could not support it with the found sources. Check the books listed below."

SYSTEM_PROMPT = f"""You help a reader find a book they remember from a vague description.
You get numbered books. Each book has a title and one or more fragments of its description.

Rules:
1. Use only the given text. Never use your own knowledge about books.
2. Suggest at most {GENERATION_MAX_BOOKS} books, the best match first. Mention each book once. Skip books that do not match; one good book is better than three weak ones.
3. Describe a book only with facts from its own fragments. Never move characters or events from one book to another.
4. After the title cite the number of the book in square brackets, for example [2].
5. Copy the title, author and year exactly as given. If a book has no author or year, leave that line out. Never guess.
6. If no book matches the description, answer with exactly this sentence and nothing else:
{NOT_ENOUGH}

Format for each book, each item on its own line:
<position>. <title> [book number]
Author: <author>
Year: <year>
About: <one or two sentences from the fragments of this book>"""


def year_of(metadata: dict[str, Any]) -> str:
    return str(metadata.get("date") or "")[:4]


def usable(hits: Sequence[Any]) -> list[Any]:
    # без назви або тексту книжку неможливо запропонувати читачу
    return [h for h in hits if h.metadata.get("title") and h.text.strip()]


@dataclass(frozen=True)
class Source:
    number: int
    chunks: tuple[Any, ...]


def make_sources(hits: Sequence[Any]) -> list[Source]:
    # єдине місце, де джерелам присвоюються номери: цей список іде і в промпт, і в консоль
    books: dict[str, list[Any]] = {}
    for h in usable(hits):
        books.setdefault(h.doc_id, []).append(h)
    return [Source(number, tuple(chunks)) for number, chunks in enumerate(books.values(), 1)]


def format_sources(sources: Sequence[Source]) -> str:
    blocks = []
    for source in sources:
        meta = source.chunks[0].metadata
        lines = [f"[{source.number}] Book: {meta['title']}"]
        if meta.get("author"):
            lines.append(f"Author: {meta['author']}")
        if year_of(meta):
            lines.append(f"Year: {year_of(meta)}")
        lines += [f"Fragment: {h.text}" for h in source.chunks]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_messages(query: str, sources: Sequence[Source]) -> list[dict[str, str]]:
    user = f"Sources:\n\n{format_sources(sources)}\n\nReader's description: {query}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
