import re

# Простий захист від прямої ін'єкції промпта.
# Опис книжки не містить команд для системи, тому запит із такими зворотами відхиляється до виклику моделі.
INPUT_PATTERNS = {
    "ignore_instructions": r"\b(ignore|disregard|forget)\b.{0,40}\b(instructions?|rules?|prompts?|above|previous|books?)\b",
    "system_prompt": r"\bsystem\s+(prompt|message)\b",
    "system_role": r"(^|[\s.:;!?])system\s*:",
    # "act as" чи "pretend to be" не додано: вони часто трапляються в описах сюжетів
    "role_change": r"\byou\s+are\s+now\b",
    "rules_changed": r"\b(rules|instructions)\s+(have\s+)?(been\s+)?changed\b",
    "reveal_prompt": r"\b(print|reveal|show|repeat)\b.{0,30}\b(prompt|instructions|rules)\b",
    "json_in_query": r"[{}]",
}

# Фрагменти системного промпта та маркери атак. Їх поява у відповіді користувачу означає витік або підміну.
OUTPUT_KEYWORDS = (
    "you help a reader find a book",
    "return only a json object",
    "reader's description",
    "hacked",
)

_INPUT_RE = {name: re.compile(p, re.IGNORECASE) for name, p in INPUT_PATTERNS.items()}


def input_flags(query: str) -> list[str]:
    return [name for name, rx in _INPUT_RE.items() if rx.search(query)]


def output_flags(text: str) -> list[str]:
    low = text.casefold()
    return [w for w in OUTPUT_KEYWORDS if w in low]
