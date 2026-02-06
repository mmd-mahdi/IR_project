from src.inverted_index import build_inverted_index
from src.preprocessing import preprocess_text


def test_inverted_index_basic_structure():
    sample_docs = {
        0: "The cat sat on the mat.",
        1: "The dog sat on the mat too.",
        2: "Cats and dogs are friends."
    }

    index = build_inverted_index(sample_docs, use_stemming=False)

    assert isinstance(index, dict)
    assert len(index) > 0
    assert all(isinstance(postings, list) for postings in index.values())
    assert all(isinstance(doc_id, int) for postings in index.values() for doc_id in postings)


def test_inverted_index_correct_postings():
    sample_docs = {
        0: "apple banana apple cherry",
        1: "banana date",
        2: "cherry date elderberry"
    }

    index = build_inverted_index(sample_docs, use_stemming=False)

    # تکرار داخل سند نباید باعث تکرار doc_id شود
    assert index.get("apple") == [0]
    assert index.get("banana") == [0, 1]
    assert index.get("cherry") == [0, 2]
    assert index.get("date") == [1, 2]
    assert index.get("elderberry") == [2]

    # واژه‌ای که وجود ندارد
    assert "fig" not in index


def test_inverted_index_doc_ids_sorted():
    sample_docs = {
        5: "test word",
        1: "word here",
        8: "another word test",
        3: "word word"
    }

    index = build_inverted_index(sample_docs, use_stemming=False)

    # لیست doc_idها باید مرتب شده باشد (صعودی)
    assert index["word"] == [1, 3, 5, 8]
    assert index["test"] == [5, 8]


def test_inverted_index_empty_or_weird_input():
    # سند خالی
    assert build_inverted_index({0: ""}) == {}

    # فقط علائم نگارشی
    assert build_inverted_index({0: "!!! @#$%^&*"}) == {}

    # اعداد
    docs_with_numbers = {0: "2023 sales 99.5", 1: "2024 target 100"}
    index = build_inverted_index(docs_with_numbers)
    assert "2023" in index
    assert "99.5" in index
    assert index["2023"] == [0]
    assert index["2024"] == [1]


def test_inverted_index_same_as_dictionary_keys():
    from src.dictionary_builder import build_dictionary

    sample_docs = {
        0: "quick brown fox",
        1: "brown fox jumps",
        2: "fox jumps over"
    }

    dict_terms = set(build_dictionary(sample_docs).keys())
    index_terms = set(build_inverted_index(sample_docs).keys())

    assert dict_terms == index_terms, "کلیدهای دیکشنری و inverted index باید یکسان باشند"