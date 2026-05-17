import re
import unicodedata

from .fetch import fetch_text
from .query import classify_question, filter_results
from .search import SearchResult, brave_search, local_web_search


def build_web_context(question: str, max_results: int = 3) -> tuple[str, list[SearchResult]]:
    intent = classify_question(question)
    raw_results = brave_search(intent.search_query, count=max(max_results * 3, 5))
    if not raw_results:
        raw_results = local_web_search(
            intent.search_query,
            count=max(max_results * 3, 5),
            encyclopedia_query=intent.subject if intent.kind == "definition" else None,
        )
    result_limit = 1 if intent.kind == "definition" else max_results
    results = filter_results(intent, raw_results)[:result_limit]
    blocks = []
    for i, result in enumerate(results, start=1):
        try:
            page_text = fetch_text(result.url, max_chars=2500)
        except Exception:
            page_text = result.snippet
        blocks.append(
            f"[{i}] {result.title}\nURL: {result.url}\nFragment: {result.snippet}\nTekst: {page_text}"
        )
    return "\n\n".join(blocks), results


def answer_from_sources(
    question: str,
    context: str,
    sources: list[SearchResult],
    include_sources: bool = False,
) -> str:
    intent = classify_question(question)
    sentences = _context_sentences(context)
    ranked = sorted(
        sentences,
        key=lambda sentence: _score_sentence(intent.subject, sentence, intent.kind),
        reverse=True,
    )
    limit = 1 if intent.kind == "definition" else 3
    picked = [
        sentence
        for sentence in ranked
        if _score_sentence(intent.subject, sentence, intent.kind) > 0
    ][:limit]
    picked = _dedupe_sentences(picked)
    if not picked:
        return "Nie znalazłem wystarczających informacji."

    answer = _clean_answer(" ".join(picked))
    if include_sources and sources:
        refs = ", ".join(f"[{i}]" for i in range(1, len(sources) + 1))
        answer = f"{answer}\n\nZrodla: {refs}"
    return answer


def build_grounded_prompt(question: str, context: str) -> str:
    intent = classify_question(question)
    guardrail = ""
    if intent.kind == "definition":
        guardrail = (
            f"Pytanie prosi o definicje pojecia: {intent.subject}. "
            "Nie odpowiadaj o uzytkownikach, nickach, profilach, Discordzie ani social mediach, "
            "chyba ze pytanie wyraznie o to prosi. "
        )

    return (
        "Odpowiedz po polsku tylko na podstawie zrodel. "
        f"{guardrail}"
        "Jesli zrodla nie wystarczaja, napisz ze nie wiesz. "
        "Nie dodawaj linkow ani listy zrodel do odpowiedzi.\n\n"
        f"Zrodla:\n{context}\n\nPytanie: {question}\nOdpowiedz:"
    )


def _context_sentences(context: str) -> list[str]:
    text_parts = []
    for line in context.splitlines():
        if line.startswith("Tekst:"):
            text_parts.append(line.removeprefix("Tekst:").strip())
        elif line.startswith("Fragment:"):
            text_parts.append(line.removeprefix("Fragment:").strip())
    clean = " ".join(text_parts)
    parts = []
    for chunk in re.split(r"(?<=[.!?])\s+", clean):
        sentence = chunk.strip()
        if 20 <= len(sentence) <= 350:
            parts.append(_ensure_sentence_end(sentence))
    return parts


def _score_sentence(subject: str, sentence: str, kind: str) -> int:
    text = _plain(sentence)
    plain_subject = _plain(subject)
    score = 0
    for term in plain_subject.split():
        if term and term in text:
            score += 8
    for term in [
        "jest",
        "to",
        "oznacza",
        "definicja",
        "owoc",
        "roslina",
        "zwierze",
        "ssak",
        "bydlo",
        "bydla",
        "domowego",
        "samica",
        "dorosla",
        "hodowlane",
        "pochodzi",
    ]:
        if term in text:
            score += 2
    if kind == "definition":
        if re.search(rf"\b{re.escape(plain_subject)}\b.*\b(jest|to|oznacza)\b", text):
            score += 12
        if re.search(rf"\b{re.escape(plain_subject)}\b\s*[-–—:]", _plain(sentence)):
            score += 24
        if text.startswith(plain_subject):
            score += 6
        if "co to jest" in text or "co to" in text:
            score -= 18
        for term in [
            "rowniez",
            "takze",
            "swietym",
            "kult",
            "bogini",
            "mitologia",
            "potocznie",
            "przyslowie",
            "haslo ma wiele znaczen",
            "wybierz",
            "&#",
        ]:
            if term in text:
                score -= 16
    for term in [
        "discord",
        "profil",
        "profile",
        "uzytkownik",
        "username",
        "konto",
        "synth id",
        "user id",
        "sklep",
        "kup",
        "cena",
        "oferta",
        "video",
    ]:
        if term in text:
            score -= 20
    return score


def _plain(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text.lower())
    without_marks = "".join(char for char in normalized if not unicodedata.combining(char))
    return re.sub(r"\s+", " ", without_marks).strip()


def _ensure_sentence_end(sentence: str) -> str:
    if sentence.endswith((".", "!", "?")):
        return sentence
    return f"{sentence}."


def _clean_answer(answer: str) -> str:
    answer = re.sub(r"\[\s*\d+\s*\]", "", answer)
    answer = re.sub(r"\s+", " ", answer).strip()
    answer = re.sub(r"\s+([,.!?])", r"\1", answer)
    answer = re.sub(
        r"\b([A-ZĄĆĘŁŃÓŚŹŻ][A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż ]{0,40})\s+[-–—]\s+",
        r"\1 to ",
        answer,
    )
    return answer


def _dedupe_sentences(sentences: list[str]) -> list[str]:
    seen = set()
    deduped = []
    for sentence in sentences:
        key = _plain(sentence)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(sentence)
    return deduped
