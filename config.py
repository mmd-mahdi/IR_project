# config.py

DATA_DIR = "data"

DICTIONARY_FILE       = "dictionary.pkl"
INVERTED_INDEX_FILE   = "inverted_index.pkl"
COMPRESSED_INDEX_FILE = "compressed_index.pkl"

# تنظیمات پیش‌فرض جستجو (در CLI بدون آرگومان اضافی استفاده می‌شود)
DEFAULT_TOP_K           = 10
DEFAULT_STEM            = False
DEFAULT_COMPRESSED      = False
DEFAULT_EXPAND_WEIGHT   = 0   # 0 یعنی خاموش - مثلاً 2 یا 3 برای فعال

# تنظیمات گسترش پرس‌وجو
EXPANSION_MIN_TERM_LENGTH    = 3
EXPANSION_EXCLUDE_STOPWORDS  = True