# src/query_expansion.py

from typing import List
from collections import Counter

# لیست ساده stopwordهای انگلیسی (می‌توانید گسترش دهید)
ENGLISH_STOPWORDS = {
    'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'of', 'for',
    'with', 'by', 'from', 'up', 'about', 'into', 'over', 'after', 'is', 'are',
    'was', 'were', 'be', 'being', 'been', 'have', 'has', 'had', 'do', 'does',
    'did', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it',
    'we', 'they', 'me', 'him', 'her', 'us', 'them', 'my', 'your', 'his', 'its',
    'our', 'their'
}


def expand_query_by_weighting(
    query: str,
    repeat_key_terms: int = 2,
    min_term_length: int = 3,
    exclude_stopwords: bool = True
) -> str:
    """
    گسترش پرس‌وجو با تکرار ترم‌های کلیدی (افزایش وزن)

    پارامترها:
        query: پرس‌وجوی ورودی (رشته)
        repeat_key_terms: تعداد تکرار هر ترم کلیدی (پیش‌فرض ۲)
        min_term_length: ترم‌های کوتاه‌تر از این طول نادیده گرفته می‌شوند
        exclude_stopwords: آیا stopwordها را حذف کنیم یا نه

    خروجی:
        پرس‌وجوی گسترش‌یافته (رشته)
    """
    # پیش‌پردازش ساده (می‌توانید از preprocess_text پروژه استفاده کنید)
    tokens = query.lower().split()
    tokens = [t for t in tokens if len(t) >= min_term_length]

    if exclude_stopwords:
        tokens = [t for t in tokens if t not in ENGLISH_STOPWORDS]

    if not tokens:
        return query  # اگر چیزی نماند، همان پرس‌وجو را برگردان

    # شمارش فرکانس در پرس‌وجو (برای تشخیص ترم‌های تکراری)
    term_count = Counter(tokens)

    expanded = []

    for term, cnt in term_count.items():
        # ترم‌های اصلی را با وزن بیشتر اضافه می‌کنیم
        expanded.extend([term] * (cnt * repeat_key_terms))

    # اگر می‌خواهید ترتیب حفظ شود، می‌توانید از لیست اصلی استفاده کنید
    # اما اینجا ساده تکرار می‌کنیم

    return " ".join(expanded)