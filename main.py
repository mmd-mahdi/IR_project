# main.py
from src.utils import read_documents, save_pickle, load_pickle
from src.dictionary_builder import build_dictionary
from src.inverted_index import build_inverted_index
import config

print("=== IR Project v2.0.0  (Inverted Index) ===")

docs = read_documents(config.DATA_DIR)
print(f"تعداد اسناد: {len(docs):,}")

# مرحله ۱ – دیکشنری (برای مرجع)
dictionary = build_dictionary(docs)
print(f"تعداد termها در دیکشنری: {len(dictionary):,}")

# مرحله ۲ – Inverted Index
index = build_inverted_index(docs, use_stemming=False)
print(f"تعداد termها در نمایه معکوس: {len(index):,}")

# ذخیره
save_pickle(index, "inverted_index.pkl")
print("نمایه معکوس ذخیره شد → inverted_index.pkl")

# نمایش نمونه
print("\nنمونه‌های نمایه معکوس (۵ term اول):")
for term, postings in list(index.items())[:5]:
    print(f"  {term:18} → {postings}")

print("\nنمونه term با بیشترین تکرار (پراکندگی در اسناد):")
most_common = max(index.items(), key=lambda x: len(x[1]))
print(f"  {most_common[0]:18} → {most_common[1]}  (در {len(most_common[1])} سند)")