import re


def preprocess_text(text: str, stem: bool = False) -> list[str]:
    """
    پیش‌پردازش دقیقاً طبق پروژه:
    1. Lowercase
    2. حذف همه کاراکترهای غیرحرفی
    3. Tokenization با regex (بدون نیاز به nltk)
    4. Stemming اختیاری (فعلاً خاموش)
    """
    # 1. Lowercase
    text = text.lower()

    # 2. فقط حروف و اعداد + فاصله نگه دار
    text = re.sub(r'[^a-z0-9\s]', '', text)

    # 3. Tokenization ساده و سریع
    tokens = re.findall(r'\b\w+\b', text)

    # 4. Stemming (اگر بعداً خواستیم فعال کنیم)
    if stem:
        from nltk.stem import PorterStemmer
        stemmer = PorterStemmer()
        tokens = [stemmer.stem(token) for token in tokens]

    return tokens