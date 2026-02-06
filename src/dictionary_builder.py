# src/dictionary_builder.py
from collections import defaultdict
from src.preprocessing import preprocess_text
from src.utils import save_pickle


def build_dictionary(docs: dict[int, str], use_stemming=False) -> dict[str, int]:
    """
    می‌سازد: term → document frequency (df)
    فقط واژه‌هایی که حداقل در یک سند ظاهر شده‌اند
    """
    term_to_doc_set = defaultdict(set)

    for doc_id, text in docs.items():
        tokens = preprocess_text(text, stem=use_stemming)
        unique_terms_in_doc = set(tokens)

        for term in unique_terms_in_doc:
            term_to_doc_set[term].add(doc_id)

    # تبدیل set به تعداد → dict مرتب‌شده
    dictionary = {term: len(doc_ids) for term, doc_ids in term_to_doc_set.items()}
    return dict(sorted(dictionary.items()))  # مرتب بر اساس الفبا