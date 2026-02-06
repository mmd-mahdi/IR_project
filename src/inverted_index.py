from collections import defaultdict
from src.preprocessing import preprocess_text
from src.utils import save_pickle


def build_inverted_index(docs: dict[int, str], use_stemming: bool = False) -> dict[str, list[int]]:
    inverted_index = defaultdict(list)

    for doc_id, text in docs.items():
        tokens = preprocess_text(text, stem=use_stemming)
        unique_terms = set(tokens)

        for term in unique_terms:
            inverted_index[term].append(doc_id)

    # مرتب‌سازی برای هر term
    for term in inverted_index:
        inverted_index[term].sort()

    return dict(sorted(inverted_index.items()))