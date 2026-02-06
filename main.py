# main.py
from src.utils import read_documents, save_pickle, load_pickle
from src.dictionary_builder import build_dictionary
import config

print("=== IR Project v1.2.0  (Dictionary مرحله ۱ قدم ۲) ===")

docs = read_documents(config.DATA_DIR)
print(f"تعداد اسناد خوانده‌شده: {len(docs):,}")

# ساخت دیکشنری
dictionary = build_dictionary(docs, use_stemming=False)
print(f"تعداد واژه‌های منحصربه‌فرد: {len(dictionary):,}")

# ذخیره
save_pickle(dictionary, config.DICTIONARY_FILE)
print(f"ذخیره شد: {config.DICTIONARY_FILE}")

# بارگذاری تست (برای اطمینان)
loaded_dict = load_pickle(config.DICTIONARY_FILE)
if loaded_dict == dictionary:
    print("✓ بارگذاری دوباره موفق بود (دیکشنری یکسان است)")
else:
    print("✗ مشکل در ذخیره/بارگذاری دیکشنری")

# نمایش نمونه‌های جالب
print("\nنمونه واژه‌ها با بیشترین df:")
sorted_by_df = sorted(dictionary.items(), key=lambda x: x[1], reverse=True)
for term, df in sorted_by_df[:8]:
    print(f"  {term:18}  → df = {df:3d}  ({df/len(docs):.0%} اسناد)")

print("\nنمونه واژه‌ها با df پایین (احتمالاً خاص):")
for term, df in list(dictionary.items())[-8:]:
    print(f"  {term:18}  → df = {df}")