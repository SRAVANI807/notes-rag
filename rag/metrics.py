def is_relevant(source, page, relevant):
    """True if this result is from a labelled source AND a labelled page."""
    return any(source == r["source"] and page in r["pages"] for r in relevant)


def hit_at_k(flags, k):
    return float(any(flags[:k]))


def reciprocal_rank(flags):
    for rank, flag in enumerate(flags, start=1):
        if flag:
            return 1.0 / rank
    return 0.0


def precision_at_k(flags, k):
    return sum(flags[:k]) / k