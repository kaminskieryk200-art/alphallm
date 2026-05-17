import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import urlparse

from .search import SearchResult


SOCIAL_DOMAINS = {
    "discord.com",
    "discord.gg",
    "disboard.org",
    "facebook.com",
    "instagram.com",
    "linkedin.com",
    "reddit.com",
    "tiktok.com",
    "twitch.tv",
    "twitter.com",
    "x.com",
    "youtube.com",
}

PREFERRED_INFO_DOMAINS = {
    "wikipedia.org",
    "encyklopedia.pwn.pl",
    "britannica.com",
    "wiktionary.org",
}

BLOCKED_DEFINITION_DOMAINS = {
    "allegro.pl",
    "amazon.com",
    "ceneo.pl",
    "ebay.com",
    "olx.pl",
    "pinterest.com",
}

PROFILE_WORDS = {
    "account",
    "discord",
    "followers",
    "konto",
    "login",
    "nick",
    "profile",
    "profil",
    "server",
    "uzytkownik",
    "user",
    "username",
    "id",
    "synth id",
    "user id",
    "userid",
    "tag",
}

LOW_QUALITY_DEFINITION_WORDS = {
    "avatar",
    "bio",
    "buy",
    "cena",
    "download",
    "followers",
    "forum",
    "gift",
    "kup",
    "marketplace",
    "meme",
    "oferta",
    "opinie",
    "price",
    "produkt",
    "ranking",
    "reels",
    "shop",
    "sklep",
    "sprzedaz",
    "sprzedaż",
    "stream",
    "subscribers",
    "tag",
    "video",
}

KNOWN_CONCEPT_HINTS = {
    "banan": ["owoc", "roslina", "jadalny"],
    "banana": ["fruit", "plant", "edible"],
    "krowa": ["zwierze", "zwierzę", "ssak", "bydlo", "bydło", "hodowla"],
}


@dataclass(frozen=True)
class QueryIntent:
    raw_question: str
    subject: str
    kind: str
    search_query: str


def classify_question(question: str) -> QueryIntent:
    normalized = _normalize(question)
    subject = _extract_subject(normalized)

    if _is_definition_question(normalized):
        terms = [subject, "definicja", "encyklopedia", "co to jest"]
        terms.extend(KNOWN_CONCEPT_HINTS.get(subject, []))
        terms.extend(_negative_social_terms())
        return QueryIntent(
            raw_question=question,
            subject=subject,
            kind="definition",
            search_query=" ".join(term for term in terms if term),
        )

    return QueryIntent(
        raw_question=question,
        subject=subject or normalized,
        kind="general",
        search_query=question,
    )


def filter_results(intent: QueryIntent, results: list[SearchResult]) -> list[SearchResult]:
    scored = []
    for result in results:
        if intent.kind == "definition" and _looks_bad_for_definition(intent, result):
            continue
        scored.append((_score_result(intent, result), result))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [result for _, result in scored]


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[?!.,;:]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _is_definition_question(text: str) -> bool:
    return bool(
        re.search(
            r"^(co to|co to jest|czym jest|czym sa|czym są|definicja|wyjasnij co to|wyjaśnij co to)\b",
            text,
        )
    )


def _extract_subject(text: str) -> str:
    patterns = [
        r"^co to jest\s+(.+)$",
        r"^co to\s+(.+)$",
        r"^czym jest\s+(.+)$",
        r"^czym sa\s+(.+)$",
        r"^czym są\s+(.+)$",
        r"^definicja\s+(.+)$",
        r"^wyjasnij co to\s+(.+)$",
        r"^wyjaśnij co to\s+(.+)$",
    ]
    for pattern in patterns:
        match = re.match(pattern, text)
        if match:
            subject = match.group(1).strip()
            return re.sub(r"\s+", " ", subject)
    return text


def _negative_social_terms() -> list[str]:
    return [
        "-discord",
        "-profil",
        "-profile",
        "-uzytkownik",
        "-user",
        "-username",
        "-konto",
        "-server",
        "-id",
        "-tag",
        "-shop",
        "-sklep",
        "-allegro",
        "-olx",
    ]


def _looks_bad_for_definition(intent: QueryIntent, result: SearchResult) -> bool:
    domain = urlparse(result.url).netloc.lower().removeprefix("www.")
    if _domain_matches(domain, SOCIAL_DOMAINS | BLOCKED_DEFINITION_DOMAINS):
        return True

    text = _plain(f"{result.title} {result.snippet} {result.url}")
    if any(word in text for word in PROFILE_WORDS | LOW_QUALITY_DEFINITION_WORDS):
        return True

    if re.search(r"\b[a-z0-9_]{10,}\b", text) and not _subject_terms_present(intent.subject, text):
        return True

    # Definition queries should stay anchored to the requested subject.
    if not _subject_terms_present(intent.subject, text):
        return True

    return False


def _score_result(intent: QueryIntent, result: SearchResult) -> int:
    domain = urlparse(result.url).netloc.lower().removeprefix("www.")
    text = _plain(f"{result.title} {result.snippet} {result.url}")
    score = 0
    if _domain_matches(domain, PREFERRED_INFO_DOMAINS):
        score += 20
    if _subject_terms_present(intent.subject, text):
        score += 10
    if intent.kind == "definition":
        for word in ("definicja", "encyklopedia", "jest", "to", "zwierze", "zwierzę", "ssak"):
            if _plain(word) in text:
                score += 2
    return score


def _subject_terms_present(subject: str, text: str) -> bool:
    normalized_subject = _plain(subject)
    normalized_text = _plain(text)
    terms = [term for term in normalized_subject.split() if len(term) >= 3]
    if not terms:
        return normalized_subject in normalized_text
    return all(term in normalized_text for term in terms)


def _domain_matches(domain: str, domains: set[str]) -> bool:
    return any(domain == blocked or domain.endswith(f".{blocked}") for blocked in domains)


def _plain(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text.lower())
    without_marks = "".join(char for char in normalized if not unicodedata.combining(char))
    return re.sub(r"\s+", " ", without_marks).strip()
