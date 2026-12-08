import argparse
from dataclasses import dataclass, field

import ollama

from src.generation.prompt import NOT_ENOUGH, UNCERTAIN, Source, build_messages, make_sources
from src.generation.validate import validate
from src.retrieval.hybrid import HybridHit, HybridRetriever, make_hybrid_retriever
from src.settings import GENERATION_MODEL, GENERATION_NUM_CTX, GENERATION_TEMPERATURE, GENERATION_TOP_K
from src.settings import MAX_ATTEMPTS, MAX_QUERY_CHARS


@dataclass
class Answer:
    text: str
    sources: list[Source]
    cited: list[int] = field(default_factory=list)
    status: str = "ok"  # ok | no_context | uncertain
    attempts: int = 0
    errors: list[str] = field(default_factory=list)  # порушення контракту в усіх спробах

    @property
    def cited_chunk_ids(self) -> list[str]:
        return [c.chunk_id for s in self.sources if s.number in self.cited for c in s.chunks]


def call_model(model: str, messages: list[dict[str, str]]) -> str:
    response = ollama.chat(model=model, messages=messages,
                           options={"temperature": GENERATION_TEMPERATURE, "num_ctx": GENERATION_NUM_CTX})
    return response.message.content.strip()


def generate(query: str, hits: list[HybridHit], model: str = GENERATION_MODEL) -> Answer:
    sources = make_sources(hits)
    if not query.strip() or not sources:
        return Answer(NOT_ENOUGH, [], status="no_context")
    messages = build_messages(query, sources)
    errors: list[str] = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        text = call_model(model, messages)
        check = validate(text, sources)
        if check.ok:
            status = "no_context" if text == NOT_ENOUGH else "ok"
            return Answer(text, sources, check.cited, status, attempt, errors)
        errors += [f"спроба {attempt}: {e}" for e in check.errors]
        # за temperature=0 повтор без пояснення дав би ту саму відповідь
        feedback = "Your answer breaks the rules: " + "; ".join(check.errors) + ". Answer again and follow the rules."
        messages = messages + [{"role": "assistant", "content": text}, {"role": "user", "content": feedback}]
    return Answer(UNCERTAIN, sources, status="uncertain", attempts=MAX_ATTEMPTS, errors=errors)


def check_query_length(query: str) -> None:
    if len(query.strip()) > MAX_QUERY_CHARS:
        raise ValueError(f"The query is too long: {len(query.strip())} characters, the limit is {MAX_QUERY_CHARS}.")


def answer(query: str, retriever: HybridRetriever, k: int = GENERATION_TOP_K) -> Answer:
    check_query_length(query)
    return generate(query, retriever.search(query, k) if query.strip() else [])


def print_sources(sources: list[Source]) -> None:
    # номер джерела той самий, що й у промпті; у режимі chunk оцінка та позиції беруться з найкращого чанка книжки
    print("\nДжерела (за оцінкою RRF):")
    print(f"{'№':<4}  {'rrf':>7}  {'dense':>5}  {'bm25':>5}  книжка")
    for source in sources:
        h = source.chunks[0]
        ids = ", ".join(c.chunk_id for c in source.chunks)
        print(f"{f'[{source.number}]':<4}  {h.score:7.5f}  {h.dense_rank or '-':>5}  {h.bm25_rank or '-':>5}  "
              f"{h.metadata.get('title', '')}  ({ids})")


def print_answer(query: str, result: Answer) -> None:
    print(f"Запит: {query}\n\n{result.text}")
    print(f"\nСтатус: {result.status}, спроб: {result.attempts}, цитовані чанки: {', '.join(result.cited_chunk_ids) or '-'}")
    for error in result.errors:
        print(f"  порушення: {error}")
    if result.sources and result.status != "no_context":
        print_sources(result.sources)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Пошук книжки за описом: гібридний пошук і генерація відповіді")
    ap.add_argument("query")
    a = ap.parse_args()
    try:
        check_query_length(a.query)  # до завантаження моделей та індексу
    except ValueError as e:
        raise SystemExit(str(e))
    try:
        print_answer(a.query, answer(a.query, make_hybrid_retriever()))
    except (ConnectionError, ollama.ResponseError) as e:
        raise SystemExit(f"Не вдалося звернутися до Ollama: {e}")
