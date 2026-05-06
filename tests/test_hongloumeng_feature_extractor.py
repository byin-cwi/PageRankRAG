from hongloumeng.feature_extractor import extract_chapter_features
from hongloumeng.schema import Chapter


def test_extract_chapter_features_aliases_and_events():
    chapter = Chapter(
        chapter_id="chapter_027",
        chapter_num=27,
        title="滴翠亭杨妃戏彩蝶 埋香冢飞燕泣残红",
        text="宝玉见黛玉葬花，心中伤感。后来又说金玉良缘、木石前盟。宝钗戴着金锁。",
        part="first_80",
    )
    features = extract_chapter_features(chapter)
    assert features["characters"]["贾宝玉"] >= 1
    assert features["characters"]["林黛玉"] >= 1
    assert features["characters"]["薛宝钗"] >= 1
    assert features["events"]["黛玉葬花"] >= 1
    assert features["themes"]["金玉良缘"] >= 1
    assert features["motifs"]["金锁"] >= 1
    assert len(features["short_excerpts"]["黛玉葬花"]) <= 120
