from src.dictionary_builder import build_dictionary
from src.utils import read_documents


def test_dictionary_structure():
    # یک دیتاست خیلی کوچک برای تست
    sample_docs = {
        0: "The cat sat on the mat.",
        1: "The dog sat on the mat too.",
        2: "Cats and dogs are friends."
    }
    dictionary = build_dictionary(sample_docs)

    assert isinstance(dictionary, dict)
    assert "the" in dictionary
    assert "cat" in dictionary
    assert "mat" in dictionary

    # چک df ها
    assert dictionary["the"] == 2  # در سند ۰ و ۱
    assert dictionary["cat"] == 1  # فقط سند ۰
    assert dictionary["cats"] == 1  # فقط سند ۲ (توجه: بدون stemming)


def test_dictionary_with_real_data():
    docs = read_documents()  # از پوشه data واقعی استفاده می‌کنه
    dictionary = build_dictionary(docs)
    assert len(dictionary) > 100  # حداقل چند صد واژه باید باشه
    assert max(dictionary.values()) == len(docs)  # واژه‌هایی مثل the باید df=تعداد کل اسناد باشه