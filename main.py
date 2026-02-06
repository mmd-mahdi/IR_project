from src.utils import read_documents, save_pickle
from src.dictionary_builder import build_dictionary
import config

print("=== IR Project v1.1.0 ===")
docs = read_documents(config.DATA_DIR)
print(f"تعداد اسناد: {len(docs)}")

dictionary = build_dictionary(docs)
print(f"تعداد واژه منحصربه‌فرد در دیکشنری: {len(dictionary)}")

# ذخیره
save_pickle(dictionary, config.DICTIONARY_FILE)
print(f"دیکشنری ذخیره شد → {config.DICTIONARY_FILE}")

# نمایش ۱۰ واژه اول به همراه df
print("\n۱۰ واژه اول دیکشنری (term → df):")
for i, (term, df) in enumerate(list(dictionary.items())[:10]):
    print(f"  {term:15} → df = {df}")