"""Rule-based, offline feature extraction for Hong Lou Meng chapters."""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from typing import Any

from .schema import Chapter

CHARACTER_ALIASES = {
    "贾宝玉": ("贾宝玉", "宝玉"),
    "林黛玉": ("林黛玉", "黛玉"),
    "薛宝钗": ("薛宝钗", "宝钗"),
    "王熙凤": ("王熙凤", "凤姐", "凤姐儿"),
    "贾母": ("贾母", "老祖宗"),
    "贾政": ("贾政",),
    "贾琏": ("贾琏",),
    "贾赦": ("贾赦",),
    "贾迎春": ("贾迎春", "迎春"),
    "贾探春": ("贾探春", "探春"),
    "贾惜春": ("贾惜春", "惜春"),
    "史湘云": ("史湘云", "湘云"),
    "妙玉": ("妙玉",),
    "袭人": ("袭人",),
    "晴雯": ("晴雯",),
    "紫鹃": ("紫鹃",),
    "香菱": ("香菱",),
    "刘姥姥": ("刘姥姥",),
    "秦可卿": ("秦可卿", "可卿"),
    "尤二姐": ("尤二姐",),
    "尤三姐": ("尤三姐",),
    "平儿": ("平儿",),
    "鸳鸯": ("鸳鸯",),
    "薛蟠": ("薛蟠",),
    "薛姨妈": ("薛姨妈",),
    "宝琴": ("宝琴",),
    "巧姐": ("巧姐",),
    "李纨": ("李纨",),
}

THEMES = ("情", "礼", "命", "梦", "假", "真", "盛衰", "家族衰败", "功名", "婚姻", "诗社", "离散", "死亡", "出家", "因果", "富贵", "还泪", "金玉良缘", "木石前盟")
MOTIFS = ("花", "落花", "葬花", "泪", "玉", "金锁", "梦", "镜", "石", "太虚幻境", "大观园", "潇湘馆", "蘅芜苑", "怡红院", "海棠", "菊花", "芙蓉", "药", "病", "雪", "月")
LOCATIONS = ("大观园", "潇湘馆", "蘅芜苑", "怡红院", "荣国府", "宁国府", "太虚幻境")
POEM_SIGNALS = ("判词", "曲", "诗", "词", "歌", "赋", "葬花吟", "金陵十二钗", "太虚幻境", "好了歌", "枉凝眉", "终身误")
EVENT_RULES = {
    "黛玉葬花": (("葬花",), ("埋香",)),
    "宝玉挨打": (("宝玉", "挨打"),),
    "元妃省亲": (("元妃", "省亲"),),
    "刘姥姥进大观园": (("刘姥姥", "大观园"),),
    "抄检大观园": (("抄检", "大观园"),),
    "宝玉成婚": (("宝玉", "成亲"), ("宝玉", "成婚"), ("宝玉", "婚")),
    "黛玉之死": (("黛玉", "死"), ("黛玉", "亡"), ("黛玉", "魂")),
    "宝玉出家": (("宝玉", "出家"),),
    "贾府败落": (("贾府", "败"), ("抄家",), ("败落",)),
    "金陵十二钗": (("金陵十二钗",),),
    "太虚幻境": (("太虚幻境",),),
    "香菱学诗": (("香菱", "学诗"),),
    "晴雯之死": (("晴雯", "死"), ("晴雯", "亡")),
    "尤二姐之死": (("尤二姐", "死"), ("尤二姐", "亡")),
}


def extract_chapter_features(chapter: Chapter) -> dict[str, Any]:
    text = chapter.title + "\n" + chapter.text
    characters = Counter()
    short_excerpts: dict[str, str] = {}
    for canonical, aliases in CHARACTER_ALIASES.items():
        count = sum(_count_term(text, alias) for alias in aliases)
        if count:
            characters[canonical] = count
            short_excerpts.setdefault(canonical, _excerpt(text, aliases[0]))

    themes = _count_terms(text, THEMES, short_excerpts)
    motifs = _count_terms(text, MOTIFS, short_excerpts)
    locations = _count_terms(text, LOCATIONS, short_excerpts)
    poems = _count_terms(text, POEM_SIGNALS, short_excerpts)
    events = Counter()
    for event, alternatives in EVENT_RULES.items():
        score = _event_score(chapter, text, event, alternatives)
        if score:
            events[event] = score
            short_excerpts.setdefault(event, _excerpt(text, next(iter(alternatives[0]))))

    phrase_stats = _phrase_stats(text, poems)
    return {
        "characters": dict(characters),
        "themes": dict(themes),
        "motifs": dict(motifs),
        "events": dict(events),
        "poems": dict(poems),
        "locations": dict(locations),
        "phrase_stats": phrase_stats,
        "short_excerpts": {key: value[:120] for key, value in short_excerpts.items() if value},
    }


def extract_all_features(chapters: list[Chapter]) -> dict[int, dict[str, Any]]:
    return {chapter.chapter_num: extract_chapter_features(chapter) for chapter in chapters}


def top_feature_counts(
    chapters: list[Chapter],
    features_by_chapter: dict[int, dict[str, Any]],
    feature_key: str,
    part: str,
    limit: int = 10,
) -> list[tuple[str, int]]:
    counts = Counter()
    for chapter in chapters:
        if chapter.part != part:
            continue
        counts.update(features_by_chapter.get(chapter.chapter_num, {}).get(feature_key, {}))
    return counts.most_common(limit)


def cooccurring_characters(features: dict[str, Any], min_count: int = 1) -> list[tuple[str, str, int]]:
    chars = [(name, count) for name, count in features.get("characters", {}).items() if count >= min_count]
    pairs: list[tuple[str, str, int]] = []
    for (left, left_count), (right, right_count) in itertools.combinations(chars, 2):
        pairs.append((left, right, min(left_count, right_count)))
    return pairs


def _event_score(chapter: Chapter, text: str, event: str, alternatives: tuple[tuple[str, ...], ...]) -> int:
    if event == "黛玉之死":
        if chapter.chapter_num < 80 or "黛玉" not in text:
            return 0
        return 1 if any(term in text for term in ("死了", "身亡", "魂归", "归天", "泪尽", "焚稿", "绝粒", "魂")) else 0
    if event == "宝玉出家" and chapter.chapter_num < 80:
        return 0
    score = 0
    for required_terms in alternatives:
        if all(term in text for term in required_terms):
            score += min(_count_term(text, required_terms[-1]), 1)
    return score


def _count_terms(text: str, terms: tuple[str, ...], short_excerpts: dict[str, str]) -> Counter:
    counts = Counter()
    for term in terms:
        count = _count_term(text, term)
        if count:
            counts[term] = count
            short_excerpts.setdefault(term, _excerpt(text, term))
    return counts


def _count_term(text: str, term: str) -> int:
    return text.count(term)


def _excerpt(text: str, term: str, max_chars: int = 120) -> str:
    index = text.find(term)
    if index < 0:
        return ""
    radius = max(20, (max_chars - len(term)) // 2)
    start = max(0, index - radius)
    end = min(len(text), index + len(term) + radius)
    excerpt = text[start:end]
    excerpt = re.sub(r"\s+", " ", excerpt).strip()
    return excerpt[:max_chars]


def _phrase_stats(text: str, poems: Counter) -> dict[str, float | int]:
    sentences = [item for item in re.split(r"[。！？；]\s*", text) if item.strip()]
    avg_sentence = sum(len(item) for item in sentences) / len(sentences) if sentences else 0.0
    return {
        "char_count": len(text),
        "sentence_count": len(sentences),
        "avg_sentence_chars": round(avg_sentence, 2),
        "dialogue_markers": text.count("道：") + text.count("说道"),
        "poem_signal_count": int(sum(poems.values())),
        "symbolic_density": round((sum(poems.values()) + text.count("梦") + text.count("泪")) / max(1, len(text)) * 1000, 4),
        "lexical_diversity_proxy": round(len(set(text)) / max(1, math.sqrt(len(text))), 4),
    }
