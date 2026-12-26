"""Multi-signal tile ranking."""

from typing import Dict, List, Optional


class TileRanker:
    """Rank tiles by a weighted sum of six signals, gated on keyword overlap.

    Signals: ``keyword``, ``confidence``, ``temporal``, ``frequency``,
    ``ghost`` and ``controversy``.

    The keyword signal is gated (a signal deadband): when the query/content
    keyword overlap drops below ``keyword_gate`` the tile scores zero.  The
    ``rank`` method then adds the priority boost (``P0`` -> +10.0,
    ``P1`` -> +1.0) on top of the gated score.
    """

    SIGNALS = {
        "keyword": 0.30, "confidence": 0.20, "temporal": 0.15,
        "frequency": 0.10, "ghost": 0.15, "controversy": 0.10,
    }

    def __init__(self, weights: Optional[Dict[str, float]] = None,
                 keyword_gate: float = 0.01):
        if weights is None:
            self.weights = dict(self.SIGNALS)
        else:
            self._validate_weights(weights, require_all=True)
            self.weights = dict(weights)
        self.keyword_gate = keyword_gate

    def _validate_weights(self, weights: Dict[str, float], require_all: bool) -> None:
        """Reject weight mappings the scorer cannot use."""
        if not isinstance(weights, dict):
            raise TypeError("weights must be a dict")
        unknown = sorted(set(weights) - set(self.SIGNALS))
        if unknown:
            raise ValueError(
                "unknown signal(s): {}".format(", ".join(unknown)))
        if require_all:
            missing = sorted(set(self.SIGNALS) - set(weights))
            if missing:
                raise ValueError(
                    "missing signal(s): {}".format(", ".join(missing)))

    def _keyword_overlap(self, query: str, content: str) -> float:
        """Jaccard overlap of the whitespace separated query/content tokens."""
        if not query:
            return 0.0
        q = set(query.lower().split())
        c = set(content.lower().split())
        if not q or not c:
            return 0.0
        return len(q & c) / len(q | c)

    def score_tile(self, tile: dict, query: str = "") -> float:
        """Weighted score of a single tile, or 0.0 when the gate blocks it."""
        content = tile.get("content", "")
        kw = self._keyword_overlap(query, content)
        if kw < self.keyword_gate:
            return 0.0

        conf = tile.get("confidence", 0.5)
        use_count = tile.get("use_count", 0)
        freq = min(use_count / max(use_count + 1, 1), 1.0)
        temporal = 1.0 if not tile.get("expired") else 0.5
        ghost = 1.0 if not tile.get("is_ghost") else 0.3
        controversy = tile.get("controversy_bonus", 0.0)

        return (kw * self.weights["keyword"] + conf * self.weights["confidence"] +
                temporal * self.weights["temporal"] + freq * self.weights["frequency"] +
                ghost * self.weights["ghost"] + controversy * self.weights["controversy"])

    def rank(self, tiles: List[dict], query: str = "", top_n: int = 10) -> List[dict]:
        """Score and order tiles by descending score.

        Each returned tile carries its score under the ``_score`` key; the
        tile dictionaries themselves are updated in place.
        """
        scored = []
        for t in tiles:
            s = self.score_tile(t, query)
            priority = t.get("priority", "P2")
            if priority == "P0":
                s += 10.0
            elif priority == "P1":
                s += 1.0
            t["_score"] = s
            scored.append(t)
        scored.sort(key=lambda x: -x.get("_score", 0))
        limit = max(0, top_n)
        return scored[:limit]

    def update_weights(self, weights: Dict[str, float]) -> None:
        """Merge partial weights into the current weight set."""
        self._validate_weights(weights, require_all=False)
        self.weights.update(weights)

    @property
    def current_weights(self) -> Dict[str, float]:
        """A copy of the current weights."""
        return dict(self.weights)