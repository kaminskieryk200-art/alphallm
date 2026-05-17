import argparse

import _path  # noqa: F401
import torch

from minillm import ByteTokenizer, GPT, GPTConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    return parser.parse_args()


def load_model(path: str, device: str) -> GPT:
    checkpoint = torch.load(path, map_location=device)
    config = GPTConfig(**checkpoint["config"])
    model = GPT(config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    tokenizer = ByteTokenizer()
    model = load_model(args.checkpoint, args.device)
    tokens = tokenizer.encode(args.prompt)
    idx = torch.tensor([tokens], dtype=torch.long, device=args.device)
    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
