# main.py
from src.utils import read_documents, save_pickle
from src.dictionary_builder import build_dictionary
from src.inverted_index import build_inverted_index
from src.preprocessing import preprocess_text
import config
import statistics  # برای محاسبه میانگین و ...

print("=== IR Project v2.2.0  – مقایسه با و بدون Stemming ===")

docs = read_documents(config.DATA_DIR)
n_docs = len(docs)
print(f"تعداد اسناد: {n_docs:,}")

# ────────────────────────────────────────
# بدون stemming
# ────────────────────────────────────────
index_no_stem = build_inverted_index(docs, use_stemming=False)
n_terms_no = len(index_no_stem)

postings_lengths_no = [len(postings) for postings in index_no_stem.values()]
avg_len_no = statistics.mean(postings_lengths_no) if postings_lengths_no else 0
max_len_no = max(postings_lengths_no) if postings_lengths_no else 0

print("\nبدون Stemming:")
print(f"  تعداد termها           : {n_terms_no:,}")
print(f"  میانگین طول postings  : {avg_len_no:.2f}")
print(f"  بیشترین طول postings  : {max_len_no:,}")

# ────────────────────────────────────────
# با stemming
# ────────────────────────────────────────
index_with_stem = build_inverted_index(docs, use_stemming=True)
n_terms_with = len(index_with_stem)

postings_lengths_with = [len(postings) for postings in index_with_stem.values()]
avg_len_with = statistics.mean(postings_lengths_with) if postings_lengths_with else 0
max_len_with = max(postings_lengths_with) if postings_lengths_with else 0

print("\nبا Stemming (Porter):")
print(f"  تعداد termها           : {n_terms_with:,}")
print(f"  میانگین طول postings  : {avg_len_with:.2f}")
print(f"  بیشترین طول postings  : {max_len_with:,}")

# ────────────────────────────────────────
# مقایسه مستقیم
# ────────────────────────────────────────
reduction_terms = (n_terms_no - n_terms_with) / n_terms_no * 100 if n_terms_no > 0 else 0
print(f"\nکاهش تعداد termها با stemming: {reduction_terms:.1f}%")

# چند نمونه term جالب برای مقایسه
print("\nچند نمونه term که بعد از stemming ادغام می‌شوند:")
sample_terms = ["run", "running", "runs", "runner", "easily", "easy", "easier"]
for t in sample_terms:
    no_stem_post = index_no_stem.get(t, [])
    stem_post = index_with_stem.get(t, [])  # احتمالاً به stem دیگری می‌رود

    stemmed_form = preprocess_text(t, stem=True)[0] if preprocess_text(t, stem=True) else "—"

    print(
        f"  {t:12} → بدون stem: {len(no_stem_post):3d} سند   |   با stem: {len(stem_post):3d} سند   (stemmed به: {stemmed_form})")