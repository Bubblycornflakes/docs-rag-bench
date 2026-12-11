"""Gold labels are character spans in source documents. A chunk is relevant to a span when it covers at least half of the span."""
MIN_COVERAGE = 0.5


def overlap(a_start, a_end, b_start, b_end):
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def covers(chunk, span, min_coverage=MIN_COVERAGE):
    """True when `chunk` is in the span's document and covers at least `min_coverage` of the span's characters."""
    if chunk.doc != span["doc"]:
        return False
    length = span["end"] - span["start"]
    if length <= 0:
        return False
    return overlap(chunk.start, chunk.end, span["start"], span["end"]) / length >= min_coverage


def covered_spans(chunk, spans):
    return {i for i, s in enumerate(spans) if covers(chunk, s)}
