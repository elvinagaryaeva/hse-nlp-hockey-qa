"""Ask one question via the same interface as the benchmark and application."""
import argparse
import json

from . import REGISTRY, create_assistant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assistant", choices=REGISTRY)
    parser.add_argument("question")
    parser.add_argument("--corpus-dir")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    assistant = create_assistant(args.assistant, corpus_dir=args.corpus_dir)
    print(json.dumps(assistant.answer(args.question, top_k=args.top_k), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
