"""Нормализация русского текста, токенизация, грубый стемминг и работа с числами."""

from __future__ import annotations

import re
import unicodedata

_DASHES = "‐‑‒–—―−"
_QUOTES = "«»„“”‟\"'‘’‚`"
_WORD_RE = re.compile(r"[0-9]+(?:[.,][0-9]+)*|[a-zа-я]+", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\d+(?:[.,:]\d+)*")

STOPWORDS = frozenset(
    """
    а без более бы был была были было быть в вам вас весь во вот все всего всех вы
    где да даже для до его ее если есть еще же за здесь и из или им их к как ко
    когда кто ли либо мы на над нас не него нее нет ни них но ну о об от по под
    при про с со так также такой там те тем то того тоже той только том ты у уже
    чем что чтобы эта эти это этого этой этом я который которая которое которые
    которых которым котором какой какая какие каком каких сколько ли же при этом
    согласно соответствии случае должен должна должны может могут будет быть
    """.split()
)

# Порядок важен: более длинные окончания проверяются первыми.
_SUFFIXES = sorted(
    """
    ями ами ого его ому ему ыми ими ией ией иям иях ях ах ов ев ей ой ий ый ая яя
    ое ее ые ие ую юю ом ем ам ям ой ей ию ия ие ии ью ья ье ьи ть ться тся ешь ет
    ют ут ит ат ят ал ил ыл ла ли ло на но ны а я о е ы и у ю ь
    """.split(),
    key=len,
    reverse=True,
)


def normalize(text: str) -> str:
    """Нормализует текст для сравнения цитат: регистр, ё, тире, кавычки, пробелы."""
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("­", "")  # мягкий перенос
    text = text.lower().replace("ё", "е")
    for ch in _DASHES:
        text = text.replace(ch, "-")
    for ch in _QUOTES:
        text = text.replace(ch, '"')
    text = text.replace(" ", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def stem(token: str) -> str:
    """Очень грубый стеммер: отрезает типичное окончание, оставляя основу >= 4 символов."""
    if token.isdigit() or len(token) <= 4:
        return token
    for suf in _SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= 4:
            return token[: -len(suf)]
    return token


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    tokens = _WORD_RE.findall(normalize(text))
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def stems(text: str, *, drop_stopwords: bool = True) -> list[str]:
    return [stem(t) for t in tokenize(text, drop_stopwords=drop_stopwords)]


def numbers(text: str) -> set[str]:
    """Числа из текста в канонической форме (запятая -> точка, без ведущих нулей)."""
    out = set()
    for raw in _NUMBER_RE.findall(normalize(text).replace(" ", "")):
        raw = raw.replace(",", ".")
        if re.fullmatch(r"\d+", raw):
            raw = str(int(raw))
        out.add(raw)
    # «100 000» в тексте разделено пробелом: добавим и слитные варианты.
    for m in re.finditer(r"\d{1,3}(?: \d{3})+", normalize(text)):
        out.add(m.group(0).replace(" ", ""))
    return out


def token_f1(prediction: str, reference: str) -> float:
    pred = stems(prediction)
    ref = stems(reference)
    if not pred or not ref:
        return 0.0
    from collections import Counter

    common = Counter(pred) & Counter(ref)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(pred)
    recall = same / len(ref)
    return 2 * precision * recall / (precision + recall)


def jaccard(a: str, b: str) -> float:
    sa, sb = set(stems(a)), set(stems(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def containment(question: str, source: str) -> float:
    """Доля содержательных основ вопроса, встречающихся в источнике."""
    q = set(stems(question))
    if not q:
        return 0.0
    s = set(stems(source))
    return len(q & s) / len(q)
