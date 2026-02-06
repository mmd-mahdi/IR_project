from collections import defaultdict
from src.preprocessing import preprocess_text
from src.utils import save_pickle


def build_inverted_index(docs: dict[int, str], use_stemming: bool = False) -> dict[str, list[int]]:
    """
    ساخت نمایه معکوس ساده:
    term → لیست docIDهایی که آن term حداقل یک بار در آن سند ظاهر شده است

    خروجی: دیکشنری مرتب‌شده (بر اساس term)
    """
    inverted_index = defaultdict(list)

    for doc_id, text in docs.items():
        tokens = preprocess_text(text, stem=use_stemming)
        unique_terms = set(tokens)  # فقط یک بار برای هر سند

        for term in unique_terms:
            inverted_index[term].append(doc_id)

    # مرتب‌سازی لیست docIDها برای هر term (برای خوانایی + آماده‌سازی فشرده‌سازی)
    for term in inverted_index:
        inverted_index[term].sort()

    # تبدیل به dict معمولی و مرتب‌سازی کلیدها
    return dict(sorted(inverted_index.items()))