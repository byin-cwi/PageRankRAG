from hongloumeng.authorship_analyzer import HongLouMengAuthorshipAnalyzer, PageRankRAGAdapter
from hongloumeng.feature_extractor import extract_all_features
from hongloumeng.graph_builder import HongLouMengGraphBuilder
from hongloumeng.report import render_markdown_report
from hongloumeng.schema import AuthorshipReport, Chapter


def _mock_report():
    chapters = [
        Chapter("chapter_001", 1, "太虚", "宝玉梦游太虚幻境，见金陵十二钗判词。黛玉还泪。", "first_80"),
        Chapter("chapter_027", 27, "葬花", "黛玉葬花，宝玉伤感，木石前盟。", "first_80"),
        Chapter("chapter_081", 81, "后部", "宝玉成婚，金玉良缘。", "last_40"),
        Chapter("chapter_098", 98, "结局", "黛玉之死，宝玉悲痛，贾府败落。", "last_40"),
    ]
    features = extract_all_features(chapters)
    graph, node_texts, stats = HongLouMengGraphBuilder().build(chapters, features)
    adapter = PageRankRAGAdapter(graph, node_texts, {"graph_stats": stats})
    return HongLouMengAuthorshipAnalyzer(adapter, graph, chapters, features).analyze("作者一致性", top_k=8)


def test_analyzer_returns_authorship_report_with_five_clusters():
    report = _mock_report()
    assert isinstance(report, AuthorshipReport)
    assert len(report.clusters) == 5
    assert "character_arc_continuity" in report.subscores
    assert report.consistency_score >= 0


def test_report_contains_required_sections():
    markdown = render_markdown_report(_mock_report())
    assert "Authorship Consistency Score" in markdown
    assert "林黛玉人物弧线" in markdown
    assert "Limitations" in markdown
