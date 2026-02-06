# ------------------------------------------------------------------------------
# main.py  —  نسخه با مرحله ۳ کامل (فشرده‌سازی Gap Encoding)
# ------------------------------------------------------------------------------
from src.vector_space import VectorSpaceModel
from src.utils import read_documents, save_pickle, load_pickle
from src.dictionary_builder import build_dictionary
from src.inverted_index import build_inverted_index
from src.compression import (
    build_compressed_index,
    get_postings_from_compressed,
    compress_postings,
    decompress_postings
)
from src.preprocessing import preprocess_text
import config
import sys
import os
import statistics

print("=== IR Project v3.1.0  – مرحله ۳ کامل (فشرده‌سازی Gap Encoding) ===")

# خواندن اسناد
docs = read_documents(config.DATA_DIR)
n_docs = len(docs)
print(f"تعداد اسناد خوانده شده: {n_docs:,}")

# مرحله ۱ — دیکشنری (برای مرجع)
dictionary = build_dictionary(docs, use_stemming=False)
print(f"تعداد termهای منحصربه‌فرد (بدون stemming): {len(dictionary):,}")

# مرحله ۲ — Inverted Index بدون stemming
index_no_stem = build_inverted_index(docs, use_stemming=False)
print(f"تعداد term در نمایه معکوس (بدون stemming): {len(index_no_stem):,}")

# مرحله ۳ — فشرده‌سازی Gap Encoding
print("\n" + "=" * 65)
print("مرحله ۳ : ساخت نمایه فشرده‌شده (Gap Encoding)")
print("=" * 65)
#مرحله 4
print("\n" + "="*70)
print("مرحله ۴ – مدل فضای برداری (Vector Space Model)")
print("="*70)

# ساخت مدل (فعلاً از نمایه بدون stemming استفاده می‌کنیم)
vsm = VectorSpaceModel(docs, index_no_stem, use_stemming=False)

# تست جستجو
test_queries = [
    "information retrieval",
    "python programming",
    "data processing",
    "machine learning"
]

print("\nنتایج جستجوی نمونه (Top-5):")
for q in test_queries:
    results = vsm.search(q, top_k=5)
    print(f"\nQuery: {q}")
    if not results:
        print("  هیچ سندی یافت نشد")
    else:
        for rank, (doc_id, score) in enumerate(results, 1):
            print(f"  {rank:2d}.  doc{doc_id:3d}   score = {score:.4f}")
compressed_index = build_compressed_index(index_no_stem)
print(f"نمایه فشرده ساخته شد → تعداد termها: {len(compressed_index):,}")

# تست صحت فشرده‌سازی و بازسازی روی چند نمونه تصادفی
print("\nتست صحت فشرده‌سازی / بازسازی (چند نمونه):")

# نمونه ۱: اولین term
if index_no_stem:
    term1 = next(iter(index_no_stem))
    orig1 = index_no_stem[term1]
    gaps1 = compressed_index[term1]
    recon1 = get_postings_from_compressed(compressed_index, term1)

    print(f"  term: {term1}")
    print(f"    اصلی       : {orig1[:15]}{' ...' if len(orig1) > 15 else ''}")
    print(f"    gaps       : {gaps1[:15]}{' ...' if len(gaps1) > 15 else ''}")
    print(f"    بازسازی    : {recon1[:15]}{' ...' if len(recon1) > 15 else ''}")
    print(f"    یکسان؟     {orig1 == recon1}")

# نمونه ۲: term با بیشترین df (معمولاً stopword)
most_common_term = max(index_no_stem.items(), key=lambda x: len(x[1]))[0]
orig2 = index_no_stem[most_common_term]
gaps2 = compressed_index[most_common_term]
recon2 = get_postings_from_compressed(compressed_index, most_common_term)

print(f"\n  term پراکنده‌ترین (بیشترین df): {most_common_term}")
print(f"    اصلی       : {orig2[:15]}{' ...' if len(orig2) > 15 else ''}")
print(f"    gaps       : {gaps2[:15]}{' ...' if len(gaps2) > 15 else ''}")
print(f"    بازسازی    : {recon2[:15]}{' ...' if len(recon2) > 15 else ''}")
print(f"    یکسان؟     {orig2 == recon2}")

# مقایسه حجم تقریبی
orig_postings_count = sum(len(p) for p in index_no_stem.values())
comp_gaps_count = sum(len(g) for g in compressed_index.values())

size_index_mem = sys.getsizeof(index_no_stem) + \
                 sum(sys.getsizeof(lst) + sum(sys.getsizeof(x) for x in lst)
                     for lst in index_no_stem.values())

size_comp_mem = sys.getsizeof(compressed_index) + \
                sum(sys.getsizeof(lst) + sum(sys.getsizeof(x) for x in lst)
                    for lst in compressed_index.values())

# حجم فایل pickle
save_pickle(index_no_stem, "temp_index_no_stem.pkl")
save_pickle(compressed_index, "temp_compressed.pkl")

size_index_file = os.path.getsize("temp_index_no_stem.pkl")
size_comp_file = os.path.getsize("temp_compressed.pkl")

os.remove("temp_index_no_stem.pkl")
os.remove("temp_compressed.pkl")

print("\n" + "-" * 65)
print("مقایسه حجم تقریبی")
print("-" * 65)
print(f"  بدون فشرده‌سازی")
print(f"     • تعداد اعداد کل          : {orig_postings_count:,}")
print(f"     • حجم تقریبی در حافظه     : ~{size_index_mem / 1024:,.1f} KiB")
print(f"     • حجم فایل pickle          : {size_index_file / 1024:,.1f} KiB")
print()
print(f"  با Gap Encoding")
print(f"     • تعداد اعداد کل          : {comp_gaps_count:,}")
print(f"     • حجم تقریبی در حافظه     : ~{size_comp_mem / 1024:,.1f} KiB")
print(f"     • حجم فایل pickle          : {size_comp_file / 1024:,.1f} KiB")
print()
print(f"  نسبت حجم فایل pickle        : {size_comp_file / size_index_file:.3f}x")
print(
    f"  نسبت تعداد اعداد            : {comp_gaps_count / orig_postings_count:.3f}x" if orig_postings_count > 0 else "—")