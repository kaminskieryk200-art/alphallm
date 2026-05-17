class ByteTokenizer:
    """UTF-8 byte tokenizer. Simple, reversible, and dependency-free."""

    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8", errors="replace"))

    def decode(self, tokens: list[int]) -> str:
        data = bytes(max(0, min(255, int(token))) for token in tokens)
        return data.decode("utf-8", errors="replace")

