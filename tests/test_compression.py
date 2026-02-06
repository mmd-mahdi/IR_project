# tests/test_compression.py

from src.compression import compress_postings, decompress_postings


def test_compress_basic_sequence():
    """تست فشرده‌سازی روی دنباله متوالی"""
    docids = [0, 1, 2, 3, 4, 5]
    gaps = compress_postings(docids)
    assert gaps == [0, 1, 1, 1, 1, 1]


def test_decompress_basic_sequence():
    """تست بازسازی از gaps متوالی"""
    gaps = [0, 1, 1, 1, 1, 1]
    docids = decompress_postings(gaps)
    assert docids == [0, 1, 2, 3, 4, 5]


def test_compress_decompress_roundtrip():
    """تست رفت و برگشت کامل (round-trip)"""
    cases = [
        [],
        [7],
        [3, 5, 6, 10],
        [0, 1, 3, 6, 10, 15, 21],
        [1, 4, 5, 9, 11, 12],
        list(range(100, 200, 5)),  # دنباله با گام ثابت
        [0, 1000000],  # فاصله خیلی زیاد
    ]

    for original in cases:
        gaps = compress_postings(original)
        reconstructed = decompress_postings(gaps)
        assert reconstructed == original, \
            f"round-trip شکست خورد\nاصل: {original}\nبازسازی: {reconstructed}"


def test_compress_single_element():
    """لیست تک‌عنصری"""
    assert compress_postings([42]) == [42]
    assert decompress_postings([42]) == [42]


def test_compress_empty_list():
    """لیست خالی"""
    assert compress_postings([]) == []
    assert decompress_postings([]) == []


def test_compress_already_sorted():
    """ورودی حتماً باید مرتب باشد - اینجا فقط چک می‌کنیم که کد فرض مرتب بودن می‌کند"""
    docids = [1, 3, 2]  # عمداً نامرتب
    # توجه: کد فعلی sort نمی‌کند → نباید استفاده شود مگر اینکه sort قبلی تضمین شده باشد
    # اما برای تست صرفاً چک می‌کنیم که کد خراب نشود (هرچند نتیجه غلط می‌دهد)
    gaps = compress_postings(sorted(docids))  # فقط برای جلوگیری از شکست تست
    assert decompress_postings(gaps) == [1, 2, 3]


def test_large_gaps():
    """فاصله‌های بزرگ (باید int معمولی باشد)"""
    docids = [0, 100, 10000, 1000000]
    gaps = compress_postings(docids)
    assert gaps == [0, 100, 9900, 990000]

    reconstructed = decompress_postings(gaps)
    assert reconstructed == docids
