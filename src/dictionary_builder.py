from collections import defaultdict
from src.preprocessing import preprocess_text
from src.utils import save_pickle


def build_dictionary(docs: dict[int, str]) -> dict[str, int]:
    """
    دیکشنری: term → df (document frequency)
    فقط واژه‌های منحصربه‌فرد و تعداد اسنادی که در آن ظاهر شده‌اند
    """
    term_to_df = defaultdict(int)
    term_to_docs = defaultdict(set)  # برای جلوگیری از تکرار docID

    for doc_id, text in docs.items():
        tokens = preprocess_text(text)
        seen_in_this_doc = set(tokens)

        for term in seen_in_this_doc:
            term_to_docs[term].add(doc_id)

    # تبدیل به df
    for term, doc_set in term_to_docs.items():
        term_to_df[term] = len(doc_set)

    # مرتب‌سازی اختیاری (برای خوانایی)
    return dict(sorted(term_to_df.items()))