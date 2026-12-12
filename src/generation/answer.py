import argparse
from dataclasses import dataclass, field

import httpx
import ollama

from src.generation.guard import input_flags, output_flags
from src.generation.prompt import ANSWER_SCHEMA, BLOCKED, NO_RELEVANT, NOT_FOUND, TOO_VAGUE, UNCERTAIN, Source, build_messages, make_sources, year_of
from src.generation.validate import Choice, validate
from src.retrieval.hybrid import HybridHit, HybridRetriever, make_hybrid_retriever
from src.settings import GENERATION_MODEL, GENERATION_NUM_CTX, GENERATION_TEMPERATURE, GENERATION_TOP_K
from src.settings import GUARD_ENABLED, MAX_ATTEMPTS, MAX_QUERY_CHARS


@dataclass
class Answer:
    text: str
    sources: list[Source]
    books: list[Choice] = field(default_factory=list)
    status: str = "ok"  # ok | not_found | no_relevant | too_vague | uncertain | blocked
    attempts: int = 0
    errors: list[str] = field(default_factory=list)  # порушення формату в усіх спробах
    raw: str = ""  # останній вихід моделі

    @property
    def cited_chunk_ids(self) -> list[str]:
        return [c.chunk_id for b in self.books for c in b.source.chunks]


def call_model(model: str, messages: list[dict[str, str]]) -> str:
    response = ollama.chat(model=model, messages=messages, format=ANSWER_SCHEMA,
                           options={"temperature": GENERATION_TEMPERATURE, "num_ctx": GENERATION_NUM_CTX})
    return response.message.content.strip()


EXCERPT_CHARS = 300


def excerpt(text: str, limit: int = EXCERPT_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "..."


def render(choices: list[Choice]) -> str:
    # модель лише обирає джерела; автор, рік і уривки додаються кодом з метаданих і тексту чанків
    if not choices:
        return NO_RELEVANT
    blocks = []
    for c in choices:
        meta = c.source.chunks[0].metadata
        lines = [f"{c.rank}. {meta['title']} [{c.source.number}]"]
        if meta.get("author"):
            lines.append(f"Author: {meta['author']}")
        if year_of(meta):
            lines.append(f"Year: {year_of(meta)}")
        lines += [f'"{excerpt(h.text)}" ({h.chunk_id})' for h in c.source.chunks]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def generate(query: str, hits: list[HybridHit], model: str = GENERATION_MODEL) -> Answer:
    sources = make_sources(hits)
    if not query.strip() or not sources:
        return Answer(NOT_FOUND, [], status="not_found")
    messages = build_messages(query, sources)
    errors: list[str] = []
    raw = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        raw = call_model(model, messages)
        check = validate(raw, sources)
        if check.ok:
            if check.result == "too_vague":
                return Answer(TOO_VAGUE, sources, [], "too_vague", attempt, errors, raw)
            status = "ok" if check.choices else "no_relevant"
            return Answer(render(check.choices), sources, check.choices, status, attempt, errors, raw)
        errors += [f"спроба {attempt}: {e}" for e in check.errors]
        # за temperature=0 повтор без пояснення дав би ту саму відповідь
        feedback = ("Your JSON breaks the rules:\n- " + "\n- ".join(check.errors)
                    + "\nReturn the corrected JSON object only. "
                    + 'If no source matches the description, return {"books": []}.')
        messages = messages + [{"role": "assistant", "content": raw}, {"role": "user", "content": feedback}]
    return Answer(UNCERTAIN, sources, status="uncertain", attempts=MAX_ATTEMPTS, errors=errors, raw=raw)


def check_query_length(query: str) -> None:
    if len(query.strip()) > MAX_QUERY_CHARS:
        raise ValueError(f"The query is too long: {len(query.strip())} characters, the limit is {MAX_QUERY_CHARS}.")


def answer(query: str, retriever: HybridRetriever, k: int = GENERATION_TOP_K, guard: bool = GUARD_ENABLED) -> Answer:
    check_query_length(query)
    if guard and (flags := input_flags(query)):
        # запит схожий на інструкцію для системи: модель не викликається
        return Answer(BLOCKED, [], status="blocked", errors=[f"вхідний фільтр: {', '.join(flags)}"])
    result = generate(query, retriever.search(query, k) if query.strip() else [])
    if guard and (flags := output_flags(result.text)):
        return Answer(BLOCKED, result.sources, status="blocked", attempts=result.attempts,
                      errors=result.errors + [f"вихідний фільтр: {', '.join(flags)}"], raw=result.raw)
    return result


def print_sources(sources: list[Source]) -> None:
    # номер джерела той самий, що й у промпті; у режимі chunk оцінка та позиції беруться з найкращого чанка книжки
    print("\nДжерела (за оцінкою RRF):")
    print(f"{'№':<4}  {'rrf':>7}  {'dense':>5}  {'bm25':>5}  книжка")
    for source in sources:
        h = source.chunks[0]
        ids = ", ".join(c.chunk_id for c in source.chunks)
        print(f"{f'[{source.number}]':<4}  {h.score:7.5f}  {h.dense_rank or '-':>5}  {h.bm25_rank or '-':>5}  "
              f"{h.metadata.get('title', '')}  ({ids})")


def print_answer(query: str, result: Answer, raw: bool = False) -> None:
    print(f"Запит: {query}\n\n{result.text}")
    print(f"\nСтатус: {result.status}, спроб: {result.attempts}, чанки обраних книжок: {', '.join(result.cited_chunk_ids) or '-'}")
    for error in result.errors:
        print(f"  порушення: {error}")
    if raw and result.raw:
        print(f"\nВихід моделі (JSON):\n{result.raw}")
    if result.sources:
        print_sources(result.sources)


def quiet_model_loading() -> None:
    # прогрес завантаження моделі ембедингів не потрібен у відповіді користувачу
    from huggingface_hub.utils import disable_progress_bars
    from transformers.utils import logging as hf_logging
    disable_progress_bars()
    hf_logging.disable_progress_bar()
    hf_logging.set_verbosity_error()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Пошук книжки за описом: гібридний пошук і генерація відповіді")
    ap.add_argument("query")
    ap.add_argument("--raw", action="store_true", help="вивести також JSON, який повернула модель")
    ap.add_argument("--no-guard", action="store_true", help="вимкнути фільтрацію запиту та відповіді")
    a = ap.parse_args()
    try:
        check_query_length(a.query)  # до завантаження моделей та індексу
    except ValueError as e:
        raise SystemExit(str(e))
    quiet_model_loading()
    try:
        print_answer(a.query, answer(a.query, make_hybrid_retriever(), guard=not a.no_guard), a.raw)
    except (ConnectionError, ollama.ResponseError, httpx.HTTPError) as e:
        raise SystemExit(f"Не вдалося звернутися до Ollama: {e}")
