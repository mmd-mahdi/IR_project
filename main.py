# main.py
from src.utils import read_documents, save_pickle
from src.dictionary_builder import build_dictionary
from src.inverted_index import build_inverted_index
from src.preprocessing import preprocess_text
import config
import statistics  # برای محاسبه میانگین و ...

# ... import های قبلی ...

from src.compression import (
    build_compressed_index,
    get_postings_from_compressed,
    compress_postings,
    decompress_postings
)

# ────────────────────────────────────────
print("\n=== مرحله ۳ – فشرده‌سازی نمایه (Gap Encoding) ===")

# فرض می‌کنیم index_no_stem یا index_with_stem داریم
# اینجا از بدون stemming استفاده می‌کنیم (می‌توانید عوض کنید)
selected_index = index_no_stem

compressed_index = build_compressed_index(selected_index)
print(f"نمایه فشرده ساخته شد – تعداد termها: {len(compressed_index):,}")

# تست صحت فشرده‌سازی / بازسازی
term_example = next(iter(selected_index))  # اولین term
original_postings = selected_index[term_example]
compressed_gaps   = compressed_index[term_example]
reconstructed    = get_postings_from_compressed(compressed_index, term_example)

print(f"\nتست صحت روی term نمونه '{term_example}':")
print(f"  اصلی       : {original_postings}")
print(f"  gaps       : {compressed_gaps}")
print(f"  بازسازی‌شده: {reconstructed}")
print(f"  یکسان است؟  {original_postings == reconstructed}")

# مقایسه حجم تقریبی (تعداد اعداد)
orig_count = sum(len(p) for p in selected_index.values())
comp_count = sum(len(g) for g in compressed_index.values())
print(f"\nتعداد کل اعداد ذخیره‌شده:")
print(f"  بدون فشرده: {orig_count:,}")
print(f"  با Gap Encoding: {comp_count:,}")
print(f"  نسبت: {comp_count/orig_count:.3f}")