import argparse

import _path  # noqa: F401
import torch

from minillm import ByteTokenizer
from scripts.generate import load_model
from tools.chatbot import WebChatbot
from tools.rag import build_grounded_prompt, build_web_context


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=350)
    parser.add_argument("--answer-mode", choices=["extractive", "model"], default="extractive")
    parser.add_argument("--show-sources", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = ByteTokenizer()
    model = None
    if args.answer_mode == "model":
        if not args.checkpoint:
            raise SystemExit("--checkpoint jest wymagany dla --answer-mode model")
        model = load_model(args.checkpoint, args.device)

    bot = WebChatbot(show_sources=args.show_sources)
    while True:
        question = input("\nTy: ").strip()
        if not question:
            continue

        if args.answer_mode == "extractive":
            response = bot.respond(question)
            if response.text:
                print(f"\n{response.text}")
            if args.show_sources:
                for i, source in enumerate(response.sources, start=1):
                    print(f"[{i}] {source.url}")
            if response.should_exit:
                break
            continue

        context, sources = build_web_context(question)
        if context:
            prompt = build_grounded_prompt(question, context)
        else:
            prompt = f"Uzytkownik: {question}\nAsystent:"
        idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=args.device)
        out = model.generate(idx, max_new_tokens=args.max_new_tokens)
        answer = tokenizer.decode(out[0].tolist())[len(prompt) :]
        print(f"\n{answer.strip()}")
        if args.show_sources:
            for i, source in enumerate(sources, start=1):
                print(f"[{i}] {source.url}")


if __name__ == "__main__":
    main()
