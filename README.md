# alphallm

Minimalny projekt LLM od zera w PyTorch.

To nie jest model klasy ChatGPT. To działający pipeline edukacyjny:

- tokenizer bajtowy UTF-8,
- decoder-only Transformer typu GPT,
- trening next-token prediction,
- generowanie tekstu z checkpointu,
- prosty moduł wyszukiwania/fetch/RAG jako warstwa narzędzi.

## Instalacja

```bash
cd /tmp/alphallm
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dane

Na start wrzuć tekst do `data/train.txt`, np. kilka MB czystego tekstu:

```bash
cat > data/train.txt <<'TXT'
To jest prosty korpus treningowy.
Model uczy sie przewidywac nastepny token.
TXT
```

## Trening

```bash
python scripts/train.py --data data/train.txt --out checkpoints/tiny.pt
```

Domyślna konfiguracja jest mała i CPU-friendly. Do GPU dodaj:

```bash
python scripts/train.py --data data/train.txt --device cuda --out checkpoints/tiny.pt
```

## Generowanie

```bash
python scripts/generate.py --checkpoint checkpoints/tiny.pt --prompt "Dawno temu"
```

## Własne darmowe web search

Projekt ma darmowy silnik web:

- Wikipedia API dla pytań definicyjnych,
- DuckDuckGo HTML jako fallback,
- filtr wyników z Discorda, profili i social mediów.

Jednorazowe pytanie:

```bash
python scripts/search_web.py "co to banan"
```

Chat bez trenowanego modelu, ale z odpowiedzią wyciąganą ze źródeł:

```bash
python scripts/chat_web.py
```

Chatbot obsługuje proste rozmowy bez internetu, np. `hej`, `dzięki`,
`mam na imię Eryk`, `jak mam na imię`. Internet odpala tylko dla pytań
informacyjnych, np. `co to banan`, `kto to Kopernik`, `jak działa silnik`.

Domyślnie chatbot pokazuje tylko odpowiedź. Linki można włączyć do debugowania:

```bash
python scripts/chat_web.py --show-sources
```

## Chat z modelem

Tryb modelowy wymaga sensownie wytrenowanego checkpointu:

```bash
python scripts/chat_web.py --answer-mode model --checkpoint checkpoints/tiny.pt
```

Nietrenowany albo prawie nietrenowany checkpoint będzie generował losowe znaki.
Do testowania internetu używaj domyślnego trybu `extractive`.

Warstwa internetu ma prosty filtr intencji. Dla pytań typu `co to banan`
wyszukiwarka dostaje query w stylu definicyjnym, a wyniki z profili,
Discorda i social mediów są odrzucane. Dzięki temu pytanie o banana
powinno prowadzić do źródeł o owocu, nie do użytkownika o takim nicku.

## Plan skalowania

1. Uruchom mini-model i sprawdź, czy loss spada.
2. Zmień tokenizer na BPE/SentencePiece.
3. Dodaj większy korpus, czyszczenie i deduplikację.
4. Zwiększ model: więcej warstw, większy embedding, dłuższy kontekst.
5. Dodaj instruction tuning na parach `user -> assistant`.
6. Dopiero potem rozbuduj RAG/web-agent.
