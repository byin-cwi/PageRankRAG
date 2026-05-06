from hongloumeng.feature_extractor import extract_all_features
from hongloumeng.pageindex_baseline import (
    build_pageindex_tree,
    render_pageindex_baseline_markdown,
    run_pageindex_authorship_baseline,
    simple_chapter_search_baseline,
)
from hongloumeng.schema import Chapter


def _chapters():
    return [
        Chapter("chapter_001", 1, "太虚幻境", "宝玉梦游太虚幻境，见金陵十二钗判词。", "first_80"),
        Chapter("chapter_027", 27, "葬花", "黛玉葬花，宝玉伤感。", "first_80"),
        Chapter("chapter_096", 96, "成婚", "宝玉成婚，金玉良缘。", "last_40"),
        Chapter("chapter_098", 98, "黛玉", "黛玉焚稿，魂归离恨天。", "last_40"),
    ]


def test_pageindex_tree_baseline_builds_part_tree():
    chapters = _chapters()
    features = extract_all_features(chapters)
    tree = build_pageindex_tree(chapters, features)
    assert tree["node_id"] == "hongloumeng_root"
    assert len(tree["nodes"]) == 2
    assert tree["nodes"][0]["nodes"][0]["node_id"] == "chapter_001"


def test_simple_chapter_search_baseline_returns_chapters():
    chapters = _chapters()
    features = extract_all_features(chapters)
    results = simple_chapter_search_baseline(chapters, features, "黛玉 葬花", ["黛玉", "葬花"], top_k=2)
    assert results
    assert results[0]["chapter_num"] in {27, 98}
    assert "excerpt" in results[0]


def test_pageindex_baseline_report_renders_markdown():
    chapters = _chapters()
    features = extract_all_features(chapters)
    report = run_pageindex_authorship_baseline(chapters, features, top_k=3)
    markdown = render_pageindex_baseline_markdown(report)
    assert "PageIndex Baseline" in markdown
    assert "林黛玉人物弧线" in markdown
    assert report.stats["cluster_count"] == 5
