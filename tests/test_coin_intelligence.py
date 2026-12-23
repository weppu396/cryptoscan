from coin_intelligence import score_direction


def test_direction_scores_are_independent_not_forced_to_sum_to_100():
    long = score_direction([("trend", "Trend", 10, 1.0)])
    short = score_direction([("trend", "Trend", 10, -1.0)])
    assert long["score"] == 100
    assert short["score"] == 0
    assert long["score"] + short["score"] != 100


def test_missing_evidence_is_not_counted_as_negative():
    result = score_direction([
        ("trend", "Trend", 10, 1.0),
        ("volume", "Volume", 10, None),
    ])
    assert result["score"] == 100
    assert result["coverage"] == 10


def test_neutral_evidence_returns_neutral_score():
    result = score_direction([("trend", "Trend", 10, 0.0)])
    assert result["score"] == 50
