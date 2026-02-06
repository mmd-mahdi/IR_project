import re
import nltk
from nltk.tokenize import word_tokenize

# فقط یک بار دانلود کن (اولین اجرا)
nltk.download('punkt', quiet=True)


def preprocess_text(text: str, stem: bool = False) -> list[str]:
    """
    مراحل پیش‌پردازش دقیقاً طبق پروژه:
    1. Lowercase
    2. حذف علائم نگارشی و کاراکترهای غیرحرفی
    3. Tokenization
    4. (اختیاری) Stemming ساده
    """
    # 1. Lowercase
    text = text.lower()

    # 2. حذف علائم نگارشی → فقط حروف و اعداد نگه دار
    text = re.sub(r'[^a-z0-9\s]', '', text)

    # 3. Tokenization با nltk
    tokens = word_tokenize(text)

    # 4. Stemming اختیاری (فعلاً خاموش، بعداً فعال می‌کنیم)
    if stem:
        from nltk.stem import PorterStemmer
        stemmer = PorterStemmer()
        tokens = [stemmer.stem(token) for token in tokens]

    return tokens