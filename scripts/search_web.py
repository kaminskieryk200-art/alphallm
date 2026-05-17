import argparse

import _path  # noqa: F401

from tools.rag import answer_from_sources, build_web_context


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--max-results", type=int, default=3)
    parser.add_argument("--show-sources", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    context, sources = build_web_context(args.question, max_results=args.max_results)
    print(answer_from_sources(args.question, context, sources, include_sources=args.show_sources))
    if args.show_sources:
        for i, source in enumerate(sources, start=1):
            print(f"[{i}] {source.title} - {source.url}")


if __name__ == "__main__":
    main()
