from hongloumeng.feature_extractor import extract_all_features
from hongloumeng.graph_builder import HongLouMengGraphBuilder, feature_node_id
from hongloumeng.schema import Chapter


def test_graph_builder_creates_chapter_feature_edges():
    chapters = [
        Chapter("chapter_001", 1, "开篇", "宝玉与黛玉谈梦，太虚幻境与金陵十二钗。", "first_80"),
        Chapter("chapter_081", 81, "后部", "宝玉成婚，黛玉之死，金玉良缘。", "last_40"),
    ]
    features = extract_all_features(chapters)
    graph, node_texts, stats = HongLouMengGraphBuilder().build(chapters, features)
    assert "chapter_001" in graph.nodes
    assert feature_node_id("character", "贾宝玉") in graph.nodes
    assert any(edge.edge_type == "appears_in" for edge in graph.edges)
    assert stats["node_type_counts"]["chapter"] == 2
    assert node_texts["chapter_001"]
