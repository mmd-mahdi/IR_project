"""
evaluation.py
بخش ارزیابی عملکرد سیستم (Precision@k)
پروژه پایانی درس بازیابی اطلاعات

این فایل مستقل از main.py اجرا می‌شود و نتایج جستجو را با قضاوت دستی (Relevance Judgment)
مقایسه می‌کند و Precision@k را محاسبه می‌نماید.

اجرا:
    python evaluation.py
"""

import sys
import os
from typing import List, Dict
from src.inverted_index import build_inverted_index

# مسیر پروژه را به sys.path اضافه می‌کنیم تا importهای src ممکن شود
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import read_documents, load_pickle
from src.vector_space import VectorSpaceModel
from src.query_expansion import expand_query_by_weighting
import config


# ────────────────────────────────────────
# پرس‌وجوهای تستی + قضاوت دستی (Relevance Judgment)
# ────────────────────────────────────────

TEST_QUERIES = [
    {
        "query": "animal pet dog cat",
        "relevant_docs": [10],           # فقط Doc10 درباره حیوانات و حیوانات خانگی است
        "description": "جستجو درباره حیوانات و حیوانات خانگی"
    },
    {
        "query": "book reading learn knowledge",
        "relevant_docs": [2],            # فقط Doc2 مستقیماً درباره کتاب و یادگیری صحبت می‌کند
        "description": "جستجو درباره کتاب و یادگیری"
    },
    {
        "query": "music song genre emotion relax",
        "relevant_docs": [6, 8],         # Doc6 و Doc8 هر دو درباره موسیقی و احساسات هستند
        "description": "جستجو درباره موسیقی و احساسات"
    },
    {
        "query": "weather sun flower bird walk picnic",
        "relevant_docs": [1, 5],         # Doc1 و Doc5 درباره آب‌وهوا و طبیعت
        "description": "جستجو درباره آب‌وهوا و طبیعت"
    }
]


def precision_at_k(retrieved: List[int], relevant: List[int], k: int) -> float:
    """
    محاسبه Precision@k
    """
    if k == 0 or not retrieved:
        return 0.0
    retrieved_top_k = retrieved[:k]
    relevant_in_top_k = len(set(retrieved_top_k) & set(relevant))
    return relevant_in_top_k / k


def run_evaluation(use_expansion: bool = False, expansion_weight: int = 2):
    """
    اجرای ارزیابی برای یک حالت خاص (با یا بدون گسترش وزن)
    """
    print("\n" + "═" * 80)
    print(f" ارزیابی عملکرد سیستم – {'با گسترش وزن ×' + str(expansion_weight) if use_expansion else 'بدون گسترش'} ")
    print("═" * 80)

    docs = read_documents(config.DATA_DIR)
    index = build_inverted_index(docs, config.DEFAULT_COMPRESSED)  # از همان تابع قبلی استفاده می‌کنیم

    vsm = VectorSpaceModel(
        docs=docs,
        inverted_index=index,
        use_stemming=config.DEFAULT_STEM
    )

    results_table = []

    for item in TEST_QUERIES:
        q = item["query"]
        relevant = item["relevant_docs"]
        desc = item["description"]

        search_q = q
        if use_expansion:
            search_q = expand_query_by_weighting(q, repeat_key_terms=expansion_weight)

        res = vsm.search(search_q, top_k=10)
        retrieved_ids = [doc_id for doc_id, _ in res]

        p5  = precision_at_k(retrieved_ids, relevant, 5)
        p10 = precision_at_k(retrieved_ids, relevant, 10)

        results_table.append({
            "query": q,
            "desc": desc,
            "p@5": p5,
            "p@10": p10,
            "retrieved_top5": retrieved_ids[:5]
        })

        print(f"\nپرس‌وجو: {q}")
        print(f"توضیح: {desc}")
        print(f"اسناد مرتبط (دستی): {relevant}")
        print(f"Precision@5  = {p5:.3f}")
        print(f"Precision@10 = {p10:.3f}")
        print(f"Top-5 برگشتی : {retrieved_ids[:5]}")
        print("-" * 70)

    # میانگین Precision
    avg_p5  = sum(r["p@5"]  for r in results_table) / len(results_table)
    avg_p10 = sum(r["p@10"] for r in results_table) / len(results_table)

    print("\n" + "═" * 80)
    print(f"میانگین Precision@5  : {avg_p5:.3f}")
    print(f"میانگین Precision@10 : {avg_p10:.3f}")
    print("═" * 80)


def main():
    print("اجرای ارزیابی سیستم ...")
    print("۱. بدون گسترش وزن")
    run_evaluation(use_expansion=False)

    print("\n۲. با گسترش وزن ×۲")
    run_evaluation(use_expansion=True, expansion_weight=2)

    print("\n۳. با گسترش وزن ×۳")
    run_evaluation(use_expansion=True, expansion_weight=3)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"خطا در اجرای ارزیابی:\n{e}")
        sys.exit(1)