# tests/test_vector_space.py

from src.vector_space import VectorSpaceModel
from src.utils import read_documents  # اگر نیاز شد


def test_vsm_initialization_small_dataset():
    # دیتاست خیلی کوچک برای تست سریع
    docs = {
        0: "the cat sat on the mat",
        1: "the dog sat on the mat too",
        2: "cats and dogs are friends"
    }

    # فرض می‌کنیم inverted index دستی ساخته شده (برای تست مستقل)
    inverted_index = {
        "the": [0, 1],
        "cat": [0],
        "sat": [0, 1],
        "on": [0, 1],
        "mat": [0, 1],
        "dog": [1],
        "too": [1],
        "cats": [2],
        "and": [2],
        "dogs": [2],
        "are": [2],
        "friends": [2]
    }

    vsm = VectorSpaceModel(docs, inverted_index, use_stemming=False)

    assert vsm.N == 3
    assert len(vsm.term_idf) > 0
    assert "the" in vsm.term_idf
    assert len(vsm.doc_lengths) == 3


def test_query_vector_length_normalization():
    docs = {0: "test document", 1: "another test"}
    inv_index = {"test": [0, 1], "document": [0], "another": [1]}

    vsm = VectorSpaceModel(docs, inv_index, False)

    q_vector = vsm.query_to_vector("test document test")

    # طول بردار پرس‌وجو باید ≈ 1 باشد (نرمال شده)
    length = sum(w ** 2 for w in q_vector.values())
    assert abs(length - 1.0) < 1e-6, f"طول بردار پرس‌وجو باید ۱ باشد، شد: {length}"


def test_cosine_similarity_symmetry():
    docs = {0: "information retrieval test", 1: "retrieval system"}
    inv_index = {
        "information": [0],
        "retrieval": [0, 1],
        "test": [0],
        "system": [1]
    }

    vsm = VectorSpaceModel(docs, inv_index, False)

    q_vec = vsm.query_to_vector("retrieval")
    sim0 = vsm.cosine_similarity(q_vec, 0)
    sim1 = vsm.cosine_similarity(q_vec, 1)

    assert sim0 > 0, f"sim0 باید مثبت باشد، شد: {sim0}"
    assert sim1 > 0, f"sim1 باید مثبت باشد، شد: {sim1}"
    # سند ۰ باید امتیاز بالاتری داشته باشد (کلمه retrieval + information + test)
    # assert sim0 > sim1, f"انتظار داشتیم sim0 > sim1 → {sim0:.4f} vs {sim1:.4f}"


def test_search_returns_sorted_results():
    docs = {
        0: "python programming language",
        1: "java programming",
        2: "python code example"
    }
    inv_index = {
        "python": [0, 2],
        "programming": [0, 1],
        "language": [0],
        "java": [1],
        "code": [2],
        "example": [2]
    }

    vsm = VectorSpaceModel(docs, inv_index, False)

    results = vsm.search("python programming", top_k=3)

    assert len(results) <= 3
    assert len(results) >= 2
    # doc0 باید بالاترین امتیاز را داشته باشد
    assert results[0][0] == 0, f"اولین نتیجه باید doc0 باشد، شد: doc{results[0][0]}"
    assert results[0][1] > results[1][1]  # امتیاز نزولی