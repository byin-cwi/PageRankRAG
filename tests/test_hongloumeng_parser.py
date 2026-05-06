from hongloumeng.parser import chapter_stats, split_chapters


def test_split_chapters_supports_chinese_and_digit_headers():
    text = """
第一回 甄士隐梦幻识通灵 贾雨村风尘怀闺秀
宝玉黛玉开篇。
第二回 贾夫人仙逝扬州城 冷子兴演说荣国府
贾府故事。
第八十一回 占旺相四美钓游鱼 奉严词两番入家塾
后四十回故事。
"""
    chapters = split_chapters(text)
    assert [chapter.chapter_num for chapter in chapters] == [1, 2, 81]
    assert chapters[0].part == "first_80"
    assert chapters[2].part == "last_40"
    assert "甄士隐" in chapters[0].title
    stats = chapter_stats(chapters)
    assert stats["chapter_count"] == 3
    assert stats["first_80_count"] == 2
    assert stats["last_40_count"] == 1


def test_split_chapters_supports_zhang_headers():
    chapters = split_chapters("第1章 第一章题目\n正文\n第2章 第二章题目\n正文")
    assert [chapter.chapter_num for chapter in chapters] == [1, 2]
