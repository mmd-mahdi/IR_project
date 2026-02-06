# src/query_expansion.py

from collections import Counter

ENGLISH_STOPWORDS = {
    'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'of', 'for',
    'with', 'by', 'from', 'up', 'about', 'into', 'over', 'after', 'is', 'are',
    'was', 'were', 'be', 'being', 'been', 'have', 'has', 'had', 'do', 'does',
    'did', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it',
    'we', 'they', 'me', 'him', 'her', 'us', 'them', 'my', 'your', 'his', 'its',
    'our', 'their'
}


def expand_query_by_weighting(
    query: str,
    repeat_key_terms: int = 2,
    min_term_length: int = 3,
    exclude_stopwords: bool = True
) -> str:
    tokens = query.lower().split()
    tokens = [t for t in tokens if len(t) >= min_term_length]

    if exclude_stopwords:
        tokens = [t for t in tokens if t not in ENGLISH_STOPWORDS]

    if not tokens:
        return query

    term_count = Counter(tokens)
    expanded = []

    for term, cnt in term_count.items():
        expanded.extend([term] * (cnt * repeat_key_terms))

    return " ".join(expanded)