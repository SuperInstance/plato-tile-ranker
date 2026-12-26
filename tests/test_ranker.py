"""Tests for the plato-tile-ranker public API.

All tests are deterministic: no network, no clocks, no sleeps.
"""

import pytest

from plato_tile_ranker import TileRanker, __version__


DEFAULT_WEIGHTS = {
    "keyword": 0.30,
    "confidence": 0.20,
    "temporal": 0.15,
    "frequency": 0.10,
    "ghost": 0.15,
    "controversy": 0.10,
}


def make_tile(**overrides):
    """A tile with sane defaults; ``content`` matches the query used below."""
    tile = {"content": "alpha", "confidence": 0.5, "use_count": 0}
    tile.update(overrides)
    return tile


@pytest.fixture
def ranker():
    return TileRanker()


# --------------------------------------------------------------------------
# construction / weight handling
# --------------------------------------------------------------------------

def test_default_weights_match_signals(ranker):
    assert ranker.current_weights == DEFAULT_WEIGHTS


def test_default_keyword_gate(ranker):
    assert ranker.keyword_gate == 0.01


def test_signal_weights_are_not_shared_with_the_class(ranker):
    ranker.update_weights({"keyword": 0.9})
    assert TileRanker.SIGNALS["keyword"] == DEFAULT_WEIGHTS["keyword"]


def test_constructor_copies_the_weights_mapping():
    weights = dict(DEFAULT_WEIGHTS)
    r = TileRanker(weights=weights)
    weights["keyword"] = 0.99
    assert r.current_weights["keyword"] == DEFAULT_WEIGHTS["keyword"]


def test_constructor_does_not_alias_the_weights_mapping():
    weights = dict(DEFAULT_WEIGHTS)
    r = TileRanker(weights=weights)
    r.update_weights({"keyword": 0.5})
    assert weights["keyword"] == DEFAULT_WEIGHTS["keyword"]


def test_custom_weights_are_used():
    weights = dict(DEFAULT_WEIGHTS, keyword=1.0)
    r = TileRanker(weights=weights)
    assert r.score_tile(make_tile(), "alpha") == pytest.approx(1.0 + 0.40)


def test_empty_weights_mapping_is_rejected():
    # An explicit empty mapping means "no weights", not "use the defaults".
    with pytest.raises(ValueError):
        TileRanker(weights={})


def test_partial_weights_mapping_is_rejected():
    with pytest.raises(ValueError):
        TileRanker(weights={"keyword": 0.5})


def test_unknown_signal_in_weights_is_rejected():
    weights = dict(DEFAULT_WEIGHTS, bogus=0.5)
    with pytest.raises(ValueError):
        TileRanker(weights=weights)


def test_non_dict_weights_are_rejected():
    with pytest.raises(TypeError):
        TileRanker(weights=[("keyword", 0.5)])


def test_update_weights_merges_partial_weights(ranker):
    ranker.update_weights({"keyword": 0.5})
    expected = dict(DEFAULT_WEIGHTS, keyword=0.5)
    assert ranker.current_weights == expected


def test_update_weights_rejects_unknown_signals(ranker):
    with pytest.raises(ValueError):
        ranker.update_weights({"bogus": 0.5})
    assert ranker.current_weights == DEFAULT_WEIGHTS


def test_update_weights_rejects_non_dict(ranker):
    with pytest.raises(TypeError):
        ranker.update_weights(None)


def test_current_weights_returns_a_copy(ranker):
    snapshot = ranker.current_weights
    snapshot["keyword"] = 0.99
    assert ranker.current_weights["keyword"] == DEFAULT_WEIGHTS["keyword"]


# --------------------------------------------------------------------------
# keyword gate / keyword overlap
# --------------------------------------------------------------------------

def test_keyword_gate_blocks_non_matching_query(ranker):
    assert ranker.score_tile(make_tile(), "zulu") == 0.0


def test_keyword_gate_blocks_empty_query(ranker):
    assert ranker.score_tile(make_tile(), "") == 0.0


def test_keyword_gate_allows_matching_query(ranker):
    assert ranker.score_tile(make_tile(), "alpha") == pytest.approx(0.70)


def test_keyword_overlap_is_case_insensitive(ranker):
    assert ranker.score_tile(make_tile(), "ALPHA") == pytest.approx(0.70)


def test_keyword_overlap_is_token_based(ranker):
    # "alpha beta" vs "alpha" -> |inter| = 1, |union| = 2 -> 0.5
    score = ranker.score_tile(make_tile(content="alpha"), "alpha beta")
    assert score == pytest.approx(0.5 * 0.30 + 0.40)


def test_keyword_overlap_uses_jaccard_ratio(ranker):
    # "a b" vs "a b c" -> 2 / 3
    score = ranker.score_tile(make_tile(content="a b c"), "a b")
    assert score == pytest.approx((2 / 3) * 0.30 + 0.40)


def test_gate_boundary_is_inclusive(ranker):
    # overlap exactly equal to the gate is not blocked
    gate_ranker = TileRanker(keyword_gate=0.5)
    assert gate_ranker.score_tile(make_tile(content="alpha"), "alpha beta") > 0.0


def test_below_gate_boundary_is_blocked(ranker):
    gate_ranker = TileRanker(keyword_gate=0.6)
    assert gate_ranker.score_tile(make_tile(content="alpha"), "alpha beta") == 0.0


def test_zero_gate_disables_gating():
    gate_ranker = TileRanker(keyword_gate=0.0)
    # empty query -> zero keyword overlap, but the other signals still count
    assert gate_ranker.score_tile(make_tile(), "") == pytest.approx(0.40)


def test_zero_gate_with_no_content():
    gate_ranker = TileRanker(keyword_gate=0.0)
    assert gate_ranker.score_tile({}, "") == pytest.approx(0.40)


# --------------------------------------------------------------------------
# individual signals
# --------------------------------------------------------------------------

def test_confidence_signal_passes_through(ranker):
    low = ranker.score_tile(make_tile(confidence=0.2), "alpha")
    high = ranker.score_tile(make_tile(confidence=0.8), "alpha")
    assert high - low == pytest.approx(0.6 * DEFAULT_WEIGHTS["confidence"])


def test_expired_tile_gets_half_temporal_signal(ranker):
    fresh = ranker.score_tile(make_tile(), "alpha")
    expired = ranker.score_tile(make_tile(expired=True), "alpha")
    assert fresh - expired == pytest.approx(0.5 * DEFAULT_WEIGHTS["temporal"])


def test_ghost_tile_gets_reduced_ghost_signal(ranker):
    normal = ranker.score_tile(make_tile(), "alpha")
    ghost = ranker.score_tile(make_tile(is_ghost=True), "alpha")
    assert normal - ghost == pytest.approx(0.7 * DEFAULT_WEIGHTS["ghost"])


def test_frequency_signal_grows_with_use_count(ranker):
    unused = ranker.score_tile(make_tile(use_count=0), "alpha")
    used = ranker.score_tile(make_tile(use_count=3), "alpha")
    assert used > unused


def test_frequency_signal_is_saturating(ranker):
    # use_count / (use_count + 1) approaches 1 but never exceeds it
    zero = ranker.score_tile(make_tile(use_count=0), "alpha")
    one = ranker.score_tile(make_tile(use_count=1), "alpha")
    assert one - zero == pytest.approx(0.5 * DEFAULT_WEIGHTS["frequency"])


def test_controversy_bonus_adds_to_the_score(ranker):
    plain = ranker.score_tile(make_tile(), "alpha")
    spicy = ranker.score_tile(make_tile(controversy_bonus=0.5), "alpha")
    assert spicy - plain == pytest.approx(0.5 * DEFAULT_WEIGHTS["controversy"])


def test_score_combines_all_signals(ranker):
    tile = make_tile(confidence=0.8, use_count=3, controversy_bonus=0.4)
    expected = (1.0 * 0.30 + 0.8 * 0.20 + 1.0 * 0.15 +
                0.75 * 0.10 + 1.0 * 0.15 + 0.4 * 0.10)
    assert ranker.score_tile(tile, "alpha") == pytest.approx(expected)


def test_missing_fields_fall_back_to_defaults():
    gate_ranker = TileRanker(keyword_gate=0.0)
    # confidence 0.5, use_count 0, not expired, not ghost, no controversy
    assert gate_ranker.score_tile({}, "") == pytest.approx(0.40)


def test_custom_weights_change_the_contribution():
    weights = dict(DEFAULT_WEIGHTS, keyword=0.0)
    r = TileRanker(weights=weights)
    assert r.score_tile(make_tile(), "alpha") == pytest.approx(0.40)


# --------------------------------------------------------------------------
# ranking
# --------------------------------------------------------------------------

def test_rank_orders_tiles_by_descending_score(ranker):
    tiles = [
        make_tile(content="alpha low", confidence=0.1),
        make_tile(content="alpha high", confidence=0.9),
        make_tile(content="alpha mid", confidence=0.5),
    ]
    ranked = ranker.rank(tiles, "alpha")
    assert [t["confidence"] for t in ranked] == [0.9, 0.5, 0.1]


def test_rank_attaches_the_score_to_each_tile(ranker):
    ranked = ranker.rank([make_tile()], "alpha")
    assert ranked[0]["_score"] == pytest.approx(0.70)


def test_rank_applies_the_p0_boost(ranker):
    tiles = [make_tile(priority="P0"), make_tile(priority="P2")]
    ranked = ranker.rank(tiles, "alpha")
    assert ranked[0]["priority"] == "P0"
    assert ranked[0]["_score"] == pytest.approx(10.70)
    assert ranked[1]["_score"] == pytest.approx(0.70)


def test_rank_applies_the_p1_boost(ranker):
    tiles = [make_tile(priority="P1"), make_tile(priority="P2")]
    ranked = ranker.rank(tiles, "alpha")
    assert ranked[0]["priority"] == "P1"
    assert ranked[0]["_score"] == pytest.approx(1.70)


def test_rank_boost_survives_the_keyword_gate(ranker):
    # A P0 tile with no keyword match still gets its priority boost.
    tiles = [make_tile(priority="P0", content="alpha"), make_tile(priority="P2", content="alpha")]
    ranked = ranker.rank(tiles, "zulu")
    assert ranked[0]["_score"] == pytest.approx(10.0)
    assert ranked[1]["_score"] == pytest.approx(0.0)


def test_rank_respects_top_n(ranker):
    tiles = [make_tile(confidence=i / 10) for i in range(5)]
    assert len(ranker.rank(tiles, "alpha", top_n=2)) == 2


def test_rank_top_n_zero_returns_nothing(ranker):
    tiles = [make_tile()]
    assert ranker.rank(tiles, "alpha", top_n=0) == []


def test_rank_negative_top_n_returns_nothing(ranker):
    tiles = [make_tile()]
    assert ranker.rank(tiles, "alpha", top_n=-3) == []


def test_rank_with_more_top_n_than_tiles(ranker):
    tiles = [make_tile()]
    assert len(ranker.rank(tiles, "alpha", top_n=50)) == 1


def test_rank_of_empty_list(ranker):
    assert ranker.rank([], "alpha") == []


def test_rank_does_not_reorder_the_input_list(ranker):
    tiles = [make_tile(confidence=0.1), make_tile(confidence=0.9)]
    ranker.rank(tiles, "alpha")
    assert tiles[0]["confidence"] == 0.1


def test_rank_is_stable_for_tied_scores(ranker):
    tiles = [make_tile(content="alpha"), make_tile(content="alpha")]
    ranked = ranker.rank(tiles, "alpha")
    assert ranked[0] is tiles[0]
    assert ranked[1] is tiles[1]


def test_rank_without_query_scores_everything_zero(ranker):
    tiles = [make_tile(content="alpha"), make_tile(content="beta")]
    ranked = ranker.rank(tiles)
    assert [t["_score"] for t in ranked] == [0.0, 0.0]


def test_rank_default_top_n_is_ten(ranker):
    tiles = [make_tile(confidence=i / 100) for i in range(25)]
    assert len(ranker.rank(tiles, "alpha")) == 10


# --------------------------------------------------------------------------
# package surface
# --------------------------------------------------------------------------

def test_package_exports_tile_ranker():
    import plato_tile_ranker

    assert plato_tile_ranker.TileRanker is TileRanker
    assert plato_tile_ranker.__all__ == ["TileRanker"]


def test_package_version():
    assert __version__ == "0.1.0"