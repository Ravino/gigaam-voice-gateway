#!/usr/bin/env python3
"""Считает WER гипотезы относительно эталона.

Использование:
    python score.py reference.json fleurs-21 hypothesis.txt

Нормализация: нижний регистр, ё -> е, вся пунктуация заменяется пробелом.
WER здесь словесный: замена, вставка и удаление слова стоят по одной ошибке.
"""
import json
import re
import sys


def normalize(text: str) -> list[str]:
    text = (text or "").lower().replace("ё", "е")
    text = re.sub(r"[^a-zа-я0-9]+", " ", text)
    return text.split()


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, ref_word in enumerate(reference, 1):
        current = [row]
        for column, hyp_word in enumerate(hypothesis, 1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (ref_word != hyp_word),
                )
            )
        previous = current
    return previous[-1]


def main() -> None:
    reference_path, key, hypothesis_path = sys.argv[1:4]
    with open(reference_path, encoding="utf-8") as handle:
        references = json.load(handle)
    with open(hypothesis_path, encoding="utf-8") as handle:
        hypothesis = handle.read()
    ref_words = normalize(references[key])
    hyp_words = normalize(hypothesis)
    errors = edit_distance(ref_words, hyp_words)
    wer = errors / max(1, len(ref_words))
    print(
        json.dumps(
            {
                "key": key,
                "wer": round(wer, 4),
                "ref_words": len(ref_words),
                "hyp_words": len(hyp_words),
                "errors": errors,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
