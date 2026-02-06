import re

def preprocess_text(text: str, stem: bool = False) -> list[str]:
    """
    پیش‌پردازش طبق پروژه:
    1. Lowercase
    2. حذف علائم نگارشی (اما اعداد و خط تیره تاریخ را نگه می‌داریم)
    3. Tokenization
    """
    # 1. به کوچک
    text = text.lower()

    # 2. حذف علائم نگارشی – اما . و - را برای اعداد و تاریخ نگه می‌داریم
    #    سپس جداگانه توکن می‌کنیم
    text = re.sub(r'[^\w\s\.-]', '', text)          # نگه داشتن . و -

    # 3. توکن‌سازی (کلمات، اعداد، اعداد با نقطه/خط‌تیره)
    tokens = re.findall(r'\b[\w\.-]+\b', text)

    # تمیز کردن اضافی: اگر چیزی فقط نقطه یا خط تیره بود → حذف
    tokens = [t for t in tokens if not re.match(r'^[\.-]+$', t)]

    # 4. stemming اختیاری
    if stem:
        from nltk.stem import PorterStemmer
        stemmer = PorterStemmer()
        tokens = [stemmer.stem(t) for t in tokens]

    return tokens