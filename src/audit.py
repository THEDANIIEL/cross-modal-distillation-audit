"""CPU-runnable evaluation primitives inspired by Ren et al. (arXiv:2612.44510).

These tools operate on predictions already produced elsewhere; they do not train
or run the paper's multimodal models. Exact answer extraction is intentionally
conservative and shared across compared systems. Any missed forms should be
reported, never silently model-specific patched.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Iterable, Sequence

_BOXED = re.compile(r"\\boxed\s*\{([^{}]*)\}")
_OPTION = re.compile(r"(?:^|\n|\s)(?:answer\s+is\s+|the\s+correct\s+answer\s+is\s*:?\s*|the\s+answer\s+is\s+|option\s+|choice\s+)(\(?[A-H]\)?|[一二三四五六七八九十]+)(?=\s|[.,;:!?)]|$)", re.IGNORECASE)
_LETTER = re.compile(r"(?:^|\n)\s*\(?([A-H])\)?[.、:]?\s*$", re.IGNORECASE)
_NUMBER = re.compile(r"[-+]?(?:\d+(?:,\d{3})*\.?\d*|\.\d+)(?:\s*/\s*[-+]?\d+(?:,\d{3})*\.?\d*)?%?")
_WORD_NUMBERS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip()).strip(" \t\r\n.,;:!?()[]{}<>\"'`“”‘’")


def normalize_answer(value: str) -> str:
    """Normalize a stated answer for equality without substring matching."""
    value = _normalize_text(value)
    if not value:
        return ""
    boxed = _BOXED.fullmatch(value)
    if boxed:
        value = _normalize_text(boxed.group(1))
    low = value.casefold()
    if low in _WORD_NUMBERS:
        return _WORD_NUMBERS[low]
    value = value.replace(",", "")
    value = re.sub(r"\s*/\s*", "/", value)
    value = re.sub(r"\s*%", "%", value)
    return value.casefold()


def _last_match(pattern: re.Pattern[str], text: str, group: int = 1) -> str | None:
    matches = list(pattern.finditer(text))
    return matches[-1].group(group) if matches else None


def extract_choice_answer(text: str) -> str | None:
    """Extract last explicitly stated choice using the paper's fixed form family."""
    matches: list[tuple[int, str]] = []
    for match in _BOXED.finditer(text):
        matches.append((match.start(), match.group(1)))
    for match in _OPTION.finditer(text):
        matches.append((match.start(), match.group(1)))
    for match in _LETTER.finditer(text):
        matches.append((match.start(), match.group(1)))
    if not matches:
        return None
    _, value = max(matches, key=lambda pair: pair[0])
    value = _normalize_text(value).strip("()[]{} ")
    if value.casefold() in _WORD_NUMBERS:
        return _WORD_NUMBERS[value.casefold()]
    return value.upper()


def extract_freeform_answer(text: str) -> str | None:
    """Apply the paper's ordered free-form fallbacks, using the last boxed value."""
    boxed = _last_match(_BOXED, text)
    if boxed is not None and _normalize_text(boxed):
        return normalize_answer(boxed)
    phrases = list(re.finditer(r"\b(?:answer|result|value)\s+is\s*[:=]?\s*(" + _NUMBER.pattern + r")", text, re.IGNORECASE))
    if phrases:
        return normalize_answer(phrases[-1].group(1))
    numbers = list(_NUMBER.finditer(text))
    if numbers:
        return normalize_answer(numbers[-1].group(0))
    end = _normalize_text(text).casefold()
    for word, digit in sorted(_WORD_NUMBERS.items(), key=lambda item: len(item[0]), reverse=True):
        if re.search(rf"\b{re.escape(word)}\s*[.!?]*$", end):
            return digit
    return None


def extract_answer(text: str, *, freeform: bool = False) -> str | None:
    """Shared, deterministic extraction entrypoint; no model-specific heuristics."""
    return extract_freeform_answer(text) if freeform else extract_choice_answer(text)


def answers_equal(prediction: str | None, gold: str, *, numeric: bool = False) -> bool:
    if prediction is None:
        return False
    p, g = normalize_answer(prediction), normalize_answer(gold)
    if not p or not g:
        return False
    if numeric:
        try:
            def as_number(v: str) -> float:
                if v.endswith("%"):
                    return float(v[:-1]) / 100.0
                if "/" in v:
                    left, right = v.split("/", 1)
                    return float(left) / float(right)
                return float(v)
            digits = len(g.split(".", 1)[1]) if "." in g else 0
            return round(as_number(p), digits) == round(as_number(g), digits)
        except (ValueError, ZeroDivisionError):
            return False
    return p == g


def forced_conclusion(text: str, max_new_tokens: int, *, closing: str = "Wait, I have spent enough time. The final answer is \\boxed{") -> str:
    """Model-free helper specifying when/what suffix the paper appends at budget."""
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    # This utility never truncates or generates; callers must pass the actual
    # budget-capped response and separately generated continuation if available.
    if len(text.split()) < max_new_tokens:
        return text
    return text.rstrip() + "\n" + closing


@dataclass(frozen=True)
class PairedAccuracy:
    n: int
    base_correct: int
    student_correct: int
    difference_points: float
    both_correct: int
    base_only: int
    student_only: int
    both_wrong: int


def paired_accuracy(base: Sequence[bool], student: Sequence[bool]) -> PairedAccuracy:
    if not base or len(base) != len(student):
        raise ValueError("need equal, non-empty paired correctness vectors")
    cells = [(bool(a), bool(b)) for a, b in zip(base, student)]
    bc, sc = sum(a for a, _ in cells), sum(b for _, b in cells)
    return PairedAccuracy(len(cells), bc, sc, 100.0 * (sc - bc) / len(cells),
                          sum(a and b for a, b in cells), sum(a and not b for a, b in cells),
                          sum(not a and b for a, b in cells), sum(not a and not b for a, b in cells))


def paired_bootstrap_difference(base: Sequence[bool], student: Sequence[bool], *, resamples: int = 3000, seed: int = 0) -> tuple[float, float, float]:
    """Paired item bootstrap CI (percentage points); stdlib-only, deterministic."""
    if not base or len(base) != len(student) or resamples <= 0:
        raise ValueError("need equal non-empty pairs and positive resamples")
    import random
    rng = random.Random(seed)
    n = len(base)
    deltas = [int(s) - int(b) for b, s in zip(base, student)]
    samples = []
    for _ in range(resamples):
        samples.append(100.0 * sum(deltas[rng.randrange(n)] for _ in range(n)) / n)
    samples.sort()
    observed = 100.0 * sum(deltas) / n
    lo = samples[max(0, math.ceil(0.025 * resamples) - 1)]
    hi = samples[min(resamples - 1, math.ceil(0.975 * resamples) - 1)]
    return observed, lo, hi


def blind_teacher_strata(teacher_correct_without_image: Sequence[bool]) -> list[str]:
    """Paper's fixed diagnostic split: blind-teacher wrong => image-requiring."""
    if not teacher_correct_without_image:
        raise ValueError("teacher labels cannot be empty")
    return ["text-solvable" if bool(correct) else "image-requiring" for correct in teacher_correct_without_image]


def stratified_paired_accuracy(base: Sequence[bool], student: Sequence[bool], strata: Sequence[str]) -> dict[str, PairedAccuracy]:
    if len(base) != len(student) or len(base) != len(strata):
        raise ValueError("base, student, strata lengths must match")
    out: dict[str, PairedAccuracy] = {}
    for label in sorted(set(strata)):
        indices = [i for i, value in enumerate(strata) if value == label]
        if indices:
            out[label] = paired_accuracy([base[i] for i in indices], [student[i] for i in indices])
    return out


def exact_chair(mentioned_objects: Iterable[Iterable[str]], hallucination_prone: Iterable[Iterable[str]], ground_truth_objects: Iterable[Iterable[str]]) -> float:
    """Pooled CHAIR using exact identity first; no embedding-similarity forgiveness.

    Inputs are per-caption object-name sets already produced by an explicitly
    documented noun/object extractor. This function doesn't claim to reproduce
    the paper's extraction pipeline or AMBER annotations.
    """
    mentioned = [set(map(_normalize_object, row)) for row in mentioned_objects]
    prone = [set(map(_normalize_object, row)) for row in hallucination_prone]
    ground = [set(map(_normalize_object, row)) for row in ground_truth_objects]
    if not mentioned or len(mentioned) != len(prone) or len(mentioned) != len(ground):
        raise ValueError("object lists must be non-empty and aligned per caption")
    hallucinated = total = 0
    for words, risk, truth in zip(mentioned, prone, ground):
        total += len(words)
        for obj in words:
            if obj in truth:
                continue
            # Exact reference behavior: flagged risky objects absent from GT
            # are hallucinations; non-annotated/open-vocab objects do not get
            # excused by semantic similarity in this conservative core.
            if obj in risk:
                hallucinated += 1
    return 100.0 * hallucinated / total if total else 0.0


def _normalize_object(value: str) -> str:
    value = _normalize_text(value).casefold()
    # Only lightweight inflection normalization; do not merge synonyms.
    if value.endswith("ies") and len(value) > 3:
        value = value[:-3] + "y"
    elif value.endswith("s") and not value.endswith(("ss", "us")) and len(value) > 3:
        value = value[:-1]
    return value


def interpolate_state_dict(base: dict[str, Sequence[float]], student: dict[str, Sequence[float]], ratio: float) -> dict[str, list[float]]:
    """Return (1-ratio)*base + ratio*student, for equally-shaped numeric tensors.

    Pure Python for small fixtures only; this is not a checkpoint merger and
    must not be used on billions of parameters in this implementation.
    """
    if not 0 <= ratio <= 1:
        raise ValueError("ratio must be in [0, 1]")
    if set(base) != set(student):
        raise ValueError("state dict keys must match exactly")
    out: dict[str, list[float]] = {}
    for key in base:
        a, b = list(base[key]), list(student[key])
        if len(a) != len(b):
            raise ValueError(f"shape mismatch at {key}")
        out[key] = [(1.0 - ratio) * float(x) + ratio * float(y) for x, y in zip(a, b)]
    return out
