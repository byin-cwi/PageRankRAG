"""Robust text loader and chapter parser for 红楼梦.txt."""

from __future__ import annotations

import re
from pathlib import Path

from .schema import Chapter

_CHAPTER_RE = re.compile(
    r"(?m)^\s*第\s*([0-9０-９一二三四五六七八九十百两〇零 ]{1,12})\s*[回章]\s*([^\n\r]*)"
)
_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_FULLWIDTH = str.maketrans("０１２３４５６７８９", "0123456789")


def load_text(path: str) -> str:
    """Load Chinese text with common encodings and normalize whitespace safely."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError("未找到 红楼梦.txt，请将文本文件放在项目根目录，或使用 --input 指定路径。")
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            return _normalize_text(target.read_text(encoding=encoding))
        except UnicodeDecodeError as exc:
            last_error = exc
    raise UnicodeDecodeError("unknown", b"", 0, 1, f"无法解码文件: {last_error}")


def split_chapters(text: str) -> list[Chapter]:
    """Split a Hong Lou Meng text into chapters.

    The parser accepts common headers such as `第一回`, `第 一 回`,
    `第1回`, `第1章`, and `第一百二十回`. It warns in chapter metadata
    instead of failing when the chapter count is not exactly 120.
    """
    matches = list(_CHAPTER_RE.finditer(text))
    chapters: list[Chapter] = []
    seen: set[int] = set()
    for index, match in enumerate(matches):
        chapter_num = _parse_chapter_number(match.group(1))
        if chapter_num is None or chapter_num in seen or chapter_num <= 0:
            continue
        seen.add(chapter_num)
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        title = _clean_title(match.group(2)) or f"第{chapter_num}回"
        body = text[start:end].strip()
        warnings: list[str] = []
        if len(body) < 100:
            warnings.append("chapter_text_short")
        chapters.append(
            Chapter(
                chapter_id=f"chapter_{chapter_num:03d}",
                chapter_num=chapter_num,
                title=title,
                text=body,
                part="first_80" if chapter_num <= 80 else "last_40",
                start_char=match.start(),
                end_char=end,
                metadata={"warnings": warnings},
            )
        )
    chapters.sort(key=lambda chapter: chapter.chapter_num)
    if len(chapters) != 120:
        for chapter in chapters:
            chapter.metadata.setdefault("parser_warnings", []).append(
                f"expected_120_chapters_parsed_{len(chapters)}"
            )
    return chapters


def chapter_stats(chapters: list[Chapter]) -> dict[str, float | int | None]:
    lengths = [len(chapter.text) for chapter in chapters]
    first_lengths = [len(chapter.text) for chapter in chapters if chapter.part == "first_80"]
    last_lengths = [len(chapter.text) for chapter in chapters if chapter.part == "last_40"]
    return {
        "chapter_count": len(chapters),
        "first_80_count": sum(1 for chapter in chapters if chapter.part == "first_80"),
        "last_40_count": sum(1 for chapter in chapters if chapter.part == "last_40"),
        "avg_chars_first_80": _avg(first_lengths),
        "avg_chars_last_40": _avg(last_lengths),
        "min_chapter_length": min(lengths) if lengths else None,
        "max_chapter_length": max(lengths) if lengths else None,
    }


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\u3000]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clean_title(value: str) -> str:
    value = re.sub(r"[ \t\u3000]+", " ", value.strip())
    return value[:80]


def _parse_chapter_number(raw: str) -> int | None:
    raw = raw.translate(_FULLWIDTH).replace(" ", "")
    if not raw:
        return None
    if raw.isdigit():
        return int(raw)
    return _parse_chinese_int(raw)


def _parse_chinese_int(value: str) -> int | None:
    if not value:
        return None
    if value == "十":
        return 10
    if "百" in value:
        head, tail = value.split("百", 1)
        hundreds = _CN_DIGITS.get(head, 1 if head == "" else None)
        if hundreds is None:
            return None
        return hundreds * 100 + (_parse_chinese_int(tail) or 0)
    if "十" in value:
        head, tail = value.split("十", 1)
        tens = _CN_DIGITS.get(head, 1 if head == "" else None)
        ones = _CN_DIGITS.get(tail, 0 if tail == "" else None)
        if tens is None or ones is None:
            return None
        return tens * 10 + ones
    total = 0
    for char in value:
        digit = _CN_DIGITS.get(char)
        if digit is None:
            return None
        total = total * 10 + digit
    return total


def _avg(values: list[int]) -> float:
    return round(sum(values) / len(values), 2) if values else 0.0
