# Roadmapa budowy LLM

## Etap 1: MiniGPT w PyTorch

Cel: działający trening od zera.

- [x] decoder-only Transformer,
- [x] tokenizer bajtowy,
- [x] trening next-token prediction,
- [x] checkpointy,
- [x] generowanie tekstu.

Co poprawić następnie:

- walidacyjny loss,
- gradient accumulation,
- mixed precision na GPU,
- lepsze logowanie,
- automatyczne wznawianie z checkpointu.

## Etap 2: Tokenizer

Tokenizer bajtowy działa, ale jest mało efektywny. Następny krok:

- BPE albo SentencePiece,
- vocabulary 16k-50k,
- osobne tokeny dla formatu czatu,
- zapis/odczyt tokenizera z dysku.

## Etap 3: Dane

Dobry LLM zależy bardziej od danych niż od samej klasy modelu.

Minimalny pipeline:

- pobieranie tekstu,
- normalizacja kodowania,
- usuwanie HTML/śmieci,
- filtrowanie jakości,
- deduplikacja,
- mieszanie domen: polski, angielski, kod, instrukcje.

Na start:

- Wikipedia,
- public domain books,
- wybrane datasety z Hugging Face,
- własne dokumenty.

## Etap 4: Skalowanie modelu

Przykładowe progi:

- 50M-150M parametrów: edukacyjny model na jednej karcie,
- 300M-1B: model zaczyna mieć sens w wąskich domenach,
- 3B+: sensowniejszy chatbot, ale koszt treningu rośnie bardzo szybko.

Do skalowania trzeba dodać:

- FSDP albo DeepSpeed,
- checkpoint sharding,
- trening wielogpu,
- monitoring GPU/VRAM,
- ewaluacje.

## Etap 5: Instruction tuning

Po pretrainingu model tylko przewiduje tekst. Żeby był chatbotem:

- format rozmowy `system/user/assistant`,
- dataset instrukcji,
- supervised fine-tuning,
- później DPO/RLHF.

## Etap 6: Internet i RAG

Model nie ma aktualnej wiedzy sam z siebie. Internet jest narzędziem obok modelu.

Pipeline:

1. użytkownik zadaje pytanie,
2. agent tworzy query,
3. web search zwraca źródła,
4. fetch pobiera treść,
5. tekst jest czyszczony i skracany,
6. model odpowiada na podstawie kontekstu,
7. odpowiedź pokazuje źródła.

Obecny kod ma prostą wersję:

- `tools/search.py`,
- `tools/fetch.py`,
- `tools/rag.py`,
- `scripts/chat_web.py`.

