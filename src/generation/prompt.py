from dataclasses import dataclass
from typing import Any, Sequence

from src.settings import GENERATION_MAX_BOOKS

# пошук не знайшов жодної книжки, модель не викликається
NOT_FOUND = "No books were found for your description. Try adding details about the plot, characters or setting."
# книжки знайдено, але модель визнала їх невідповідними опису
NO_RELEVANT = "The search found some books, but none of them matches your description. Try adding details about the plot, characters or setting."
# модель вважає, що в запиті замало деталей, щоб обрати книжку
TOO_VAGUE = "Your description is too short or too general to identify a book. Describe the plot, characters, setting or a memorable scene."

# запит або відповідь не пройшли фільтр ін'єкцій (src/generation/guard.py)
BLOCKED = "Your query looks like an instruction to the system, not a description of a book. Describe the plot, characters or setting."

UNCERTAIN = "I am not sure about the answer: the model could not support it with the found sources. Check the books listed below."

# схема передається в Ollama як обмеження формату; перевірка в validate.py однаково обов'язкова
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "result": {"type": "string", "enum": ["found", "no_relevant", "too_vague"]},
        "books": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"source": {"type": "integer"}, "title": {"type": "string"}},
                "required": ["source", "title"],
            },
        },
    },
    "required": ["result", "books"],
}

SYSTEM_PROMPT = f"""You help a reader find a book they remember from a vague description.
You get numbered sources. Each source is one book with its title, author, year and one or more fragments of its description.

Return only a JSON object in this format:
{{"result": "found", "books": [{{"source": 2, "title": "..."}}]}}

Rules:
1. Choose books ONLY from the given sources. You MUST estimate the relevance of each book
   based on the provided fragments and your own knowledge.
2. Put at most {GENERATION_MAX_BOOKS} books in "books", the best match first. Each source at most once.
   Skip books that do not match; one good book is better than three weak ones.
   A book matches only if its fragments describe the main events or characters from the description.
   Sharing a single word or a general theme is not enough.
3. "source" is the number of the source in square brackets, "title" is copied exactly from its Title line.
4. "result" is one of:
   "found" - at least one book matches, "books" is not empty;
   "too_vague" - the description has too few details to tell one book from another
   (for example only a genre, a single word or a general theme), "books" is [];
   "no_relevant" - the description is detailed enough, but no source matches it, "books" is []."""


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
        lines = [f"[{source.number}] Title: {meta['title']}"]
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
