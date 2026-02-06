# config.py
# تمام تنظیمات پیش‌فرض و فعال/غیرفعال سیستم اینجا مدیریت می‌شود

# مسیر پوشه اسناد
DATA_DIR = "data"

# مسیر فایل‌های ذخیره‌شده (می‌توانید تغییر دهید)
DICTIONARY_FILE     = "dictionary.pkl"
INVERTED_INDEX_FILE = "inverted_index.pkl"
COMPRESSED_INDEX_FILE = "compressed_index.pkl"

# تنظیمات پیش‌فرض جستجو (در CLI بدون آرگومان استفاده می‌شود)
DEFAULT_QUERY       = "information retrieval"   # فقط برای تست سریع
DEFAULT_TOP_K       = 10
DEFAULT_STEM        = False                     # stemming فعال/غیرفعال
DEFAULT_COMPRESSED  = False                     # استفاده از نمایه فشرده
DEFAULT_EXPAND_WEIGHT = 0                       # 0 = بدون افزایش وزن ترم‌ها
                                                # مثلاً 2 یا 3 برای فعال‌سازی

# تنظیمات Query Expansion (افزایش وزن ترم‌های کلیدی)
EXPANSION_MIN_TERM_LENGTH = 3
EXPANSION_EXCLUDE_STOPWORDS = True