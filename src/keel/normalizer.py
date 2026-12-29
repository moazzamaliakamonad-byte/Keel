import re

_FINAL_ANSWER_RE = re.compile(r"final\s+answer\s*:\s*", re.IGNORECASE)
_NUMBER_WITH_COMMAS_RE = re.compile(r"^-?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_COMMA_SPACING_RE = re.compile(r"\s*,(?!\d{3}\b)\s*")
_LIST_CONJ_RE = re.compile(r",\s+(?:and|or)\s+", re.IGNORECASE)
_LEADING_ARTICLE_RE = re.compile(r"^(?:a|an|the)\s+", re.IGNORECASE)

def _strip_wrappers(text: str) -> str:
    """Keep only the text after FINAL ANSWER: and peel off outer wrappers."""
    cleaned = _FINAL_ANSWER_RE.split(text)[-1].strip()
    cleaned = " ".join(cleaned.split())

    while True:
        prev = cleaned
        cleaned = cleaned.rstrip(".").strip()
        for wrapper in ("**", "`", '"', "'"):
            if (
                len(cleaned) >= 2 * len(wrapper)
                and cleaned.startswith(wrapper)
                and cleaned.endswith(wrapper)
            ):
                cleaned = cleaned[len(wrapper) : -len(wrapper)].strip()
        if cleaned == prev:
            break

    return cleaned

def normalize_answer(raw: str) -> str:
    """Apply deterministic GAIA exact-match cleanup to a model's final answer."""
    cleaned = _strip_wrappers(raw)

    if _NUMBER_WITH_COMMAS_RE.fullmatch(cleaned):
        return cleaned.replace(",", "")

    cleaned = _COMMA_SPACING_RE.sub(", ", cleaned)
    cleaned = _LIST_CONJ_RE.sub(", ", cleaned)
    cleaned = _LEADING_ARTICLE_RE.sub("", cleaned)
    return cleaned