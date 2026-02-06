from typing import List


def compress_postings(sorted_docids: List[int]) -> List[int]:
    """
    Gap Encoding ساده:
    ورودی: لیست مرتب‌شده docIDها (صعودی)
    خروجی: لیست اختلاف‌ها (gaps)

    مثال:
        [3, 5, 6, 10]  →  [3, 2, 1, 4]
    """
    if not sorted_docids:
        return []

    gaps = [sorted_docids[0]]  # اولین docID بدون تغییر
    for i in range(1, len(sorted_docids)):
        gap = sorted_docids[i] - sorted_docids[i - 1]
        gaps.append(gap)

    return gaps


def decompress_postings(gaps: List[int]) -> List[int]:
    """
    بازسازی لیست docIDها از روی gaps

    مثال:
        [3, 2, 1, 4]  →  [3, 5, 6, 10]
    """
    if not gaps:
        return []

    docids = [gaps[0]]
    for gap in gaps[1:]:
        next_docid = docids[-1] + gap
        docids.append(next_docid)

    return docids


def build_compressed_index(inverted_index: dict) -> dict:
    """
    ساخت نمایهٔ فشرده‌شده از روی نمایهٔ معمولی
    """
    compressed = {}
    for term, postings in inverted_index.items():
        # postings باید از قبل مرتب شده باشد
        compressed[term] = compress_postings(postings)
    return compressed


def get_postings_from_compressed(compressed_index: dict, term: str) -> List[int]:
    """
    بازیابی postings یک term از نمایه فشرده
    """
    gaps = compressed_index.get(term, [])
    return decompress_postings(gaps)