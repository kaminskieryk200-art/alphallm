import re
from dataclasses import dataclass, field

from .rag import answer_from_sources, build_web_context
from .search import SearchResult


EXIT_COMMANDS = {"exit", "quit", "q", "wyjdz", "wyjdź", "koniec", "stop"}

GREETING_PATTERNS = {
    "hej",
    "czesc",
    "cześć",
    "siema",
    "witaj",
    "hello",
    "hi",
}

THANKS_PATTERNS = {
    "dzieki",
    "dzięki",
    "dziekuje",
    "dziękuję",
    "thx",
    "thanks",
}

WEB_TRIGGERS = (
    "co",
    "co to",
    "co to jest",
    "czy",
    "czym jest",
    "czym sa",
    "czym są",
    "dla czego",
    "do czego",
    "kto to",
    "kto to jest",
    "ile",
    "jak",
    "kiedy",
    "gdzie",
    "dlaczego",
    "jak działa",
    "jak dziala",
    "wyjasnij",
    "wyjaśnij",
    "definicja",
    "aktualnie",
    "najnowsze",
    "dzisiaj",
    "po co",
)


@dataclass
class ChatResponse:
    text: str
    should_exit: bool = False
    sources: list[SearchResult] = field(default_factory=list)


class WebChatbot:
    def __init__(self, show_sources: bool = False):
        self.show_sources = show_sources
        self.user_name: str | None = None
        self.history: list[tuple[str, str]] = []

    def respond(self, message: str) -> ChatResponse:
        text = message.strip()
        normalized = _normalize(text)
        if not normalized:
            return ChatResponse("")

        if normalized in EXIT_COMMANDS:
            return ChatResponse("Do zobaczenia.", should_exit=True)

        remembered = self._remember_user_name(text)
        if remembered:
            return self._finalize(text, f"Zapamiętałem, {remembered}.")

        if _asks_for_name(normalized):
            if self.user_name:
                return self._finalize(text, f"Masz na imię {self.user_name}.")
            return self._finalize(text, "Nie znam jeszcze twojego imienia.")

        if normalized in GREETING_PATTERNS:
            return self._finalize(text, "Hej. O co chcesz zapytać?")

        if normalized in THANKS_PATTERNS:
            return self._finalize(text, "Nie ma sprawy.")

        if _looks_like_web_question(text, normalized):
            context, sources = build_web_context(text)
            if context:
                answer = answer_from_sources(
                    text,
                    context,
                    sources,
                    include_sources=self.show_sources,
                )
                return self._finalize(text, answer, sources)
            return self._finalize(text, "Nie znalazłem wystarczających informacji.")

        return self._finalize(
            text,
            "Mogę odpowiadać na pytania i szukać informacji w internecie. Zadaj konkretne pytanie.",
        )

    def _remember_user_name(self, text: str) -> str | None:
        normalized = _normalize(text)
        patterns = [
            r"^mam na imie\s+(.+)$",
            r"^mam na imię\s+(.+)$",
            r"^nazywam sie\s+(.+)$",
            r"^nazywam się\s+(.+)$",
        ]
        for pattern in patterns:
            match = re.match(pattern, normalized)
            if match:
                name = match.group(1).strip().split()[0].capitalize()
                self.user_name = name
                return name
        return None

    def _finalize(
        self,
        user_message: str,
        answer: str,
        sources: list[SearchResult] | None = None,
    ) -> ChatResponse:
        self.history.append((user_message, answer))
        self.history = self.history[-8:]
        return ChatResponse(answer, sources=sources or [])


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[?!.,;:]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _asks_for_name(text: str) -> bool:
    return text in {
        "jak mam na imie",
        "jak mam na imię",
        "pamietasz moje imie",
        "pamiętasz moje imię",
    }


def _looks_like_web_question(raw_text: str, normalized_text: str) -> bool:
    if raw_text.strip().endswith("?"):
        return True
    return normalized_text.startswith(WEB_TRIGGERS)
