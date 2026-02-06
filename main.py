# main.py
# نسخه یکپارچه تا مرحله ۴ (Vector Space Model) – v4.1.0

import math
import sys
import os
import statistics
from collections import Counter, defaultdict

from src.utils import read_documents, save_pickle, load_pickle
from src.preprocessing import preprocess_text
from src.dictionary_builder import build_dictionary
from src.inverted_index import build_inverted_index
from src.compression import build_compressed_index, get_postings_from_compressed
from src.vector_space import VectorSpaceModel
import config


def main():
    print("=== IR Project v4.1.0  (تا مدل فضای برداری) ===")
    print(f"مسیر پوشه اسناد: {config.DATA_DIR}\n")

    # ────────────────────────────────────────
    # مرحله ۰: خواندن اسناد
    # ────────────────────────────────────────
    docs = read_documents(config.DATA_DIR)
    n_docs = len(docs)
    if n_docs == 0:
        print("خطا: هیچ سندی در پوشه data یافت نشد!")
        return
    print(f"تعداد اسناد خوانده شده: {n_docs:,}\n")

    # ────────────────────────────────────────
    # مرحله ۱: Dictionary + Inverted Index
    # ────────────────────────────────────────
    print("ساخت دیکشنری و نمایه معکوس ...")

    dict_no_stem = build_dictionary(docs, use_stemming=False)
    index_no_stem = build_inverted_index(docs, use_stemming=False)

    dict_with_stem = build_dictionary(docs, use_stemming=True)
    index_with_stem = build_inverted_index(docs, use_stemming=True)

    print(f"تعداد term بدون stemming : {len(dict_no_stem):,}")
    print(f"تعداد term با stemming    : {len(dict_with_stem):,}")
    print(f"کاهش واژه‌ها با stemming : {len(dict_no_stem) - len(dict_with_stem):,} ({(len(dict_no_stem) - len(dict_with_stem)) / len(dict_no_stem) * 100:.1f}%)\n")

    # ────────────────────────────────────────
    # مرحله ۳: فشرده‌سازی (روی نسخه بدون stemming)
    # ────────────────────────────────────────
    print("فشرده‌سازی نمایه معکوس (Gap Encoding) ...")
    compressed_no_stem = build_compressed_index(index_no_stem)

    # تست صحت یک نمونه
    if index_no_stem:
        sample_term = next(iter(index_no_stem))
        orig = index_no_stem[sample_term]
        gaps = compressed_no_stem[sample_term]
        recon = get_postings_from_compressed(compressed_no_stem, sample_term)
        ok = (orig == recon)
        print(f"نمونه term '{sample_term}' → بازسازی موفق؟ {ok}")

    # ────────────────────────────────────────
    # مرحله ۴: Vector Space Model + جستجوی نمونه
    # ────────────────────────────────────────
    print("\n" + "═"*70)
    print("مدل فضای برداری (Vector Space Model) – بدون stemming")
    print("═"*70)

    vsm = VectorSpaceModel(
        docs=docs,
        inverted_index=index_no_stem,
        use_stemming=False
    )

    test_queries = [
        "Animals play an important role",
        "python programming",
        "machine learning",
        "data mining",
        "neural network",
        "database system",
    ]

    for q in test_queries:
        results = vsm.search(q, top_k=6)
        print(f"\nQuery: «{q}»")
        if not results:
            print("   هیچ سندی با امتیاز مثبت یافت نشد")
            continue

        for rank, (doc_id, score) in enumerate(results, 1):
            snippet = docs[doc_id][:140].replace("\n", " ").strip() + "..."
            print(f"  {rank:2}.  doc{doc_id:4d}   {score:>6.4f}   {snippet}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\nخطا در اجرای برنامه:")
        print(e)
        sys.exit(1)