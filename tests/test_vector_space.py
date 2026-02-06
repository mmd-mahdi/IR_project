# tests/test_vector_space_real_data.py
# v6.5.0 - تست‌های مبتنی بر ۱۰ سند واقعی پروژه

import pytest
from src.query_expansion import expand_query_by_weighting
from src.vector_space import VectorSpaceModel
from src.utils import read_documents
import config


# ---------------------------------------------------------------------------
# فرض می‌کنیم اسناد از پوشه data خوانده می‌شوند
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_docs():
    """بارگذاری ۱۰ سند واقعی یک بار برای همه تست‌ها"""
    docs = read_documents(config.DATA_DIR)
    assert len(docs) == 10, "تعداد اسناد باید دقیقاً ۱۰ باشد"
    return docs


@pytest.fixture(scope="module")
def real_inverted_index(real_docs):
    """ساخت نمایه معکوس بر اساس اسناد واقعی (بدون stemming)"""
    from src.inverted_index import build_inverted_index
    return build_inverted_index(real_docs, use_stemming=False)


def test_vsm_loads_real_documents(real_docs):
    """چک می‌کند که ۱۰ سند به درستی بارگذاری شده‌اند"""
    assert len(real_docs) == 10
    assert all(isinstance(text, str) and len(text.strip()) > 20 for text in real_docs.values())


def test_animal_related_query(real_docs, real_inverted_index):
    vsm = VectorSpaceModel(real_docs, real_inverted_index, use_stemming=True)
    results = vsm.search("animals pets dogs cats endangered protection", top_k=5)

    assert len(results) > 0
    top_doc_ids = [doc_id for doc_id, _ in results[:3]]
    assert 10 in top_doc_ids[:3], f"Doc10 باید در ۳ تای اول باشد، نتایج فعلی: {top_doc_ids}"
def test_music_query(real_docs, real_inverted_index):
    """پرس‌وجو درباره موسیقی باید Doc6 و Doc8 را بالا بیاورد"""
    vsm = VectorSpaceModel(real_docs, real_inverted_index, use_stemming=False)
    results = vsm.search("music emotion song genre", top_k=5)

    top_doc_ids = [doc_id for doc_id, _ in results[:4]]
    assert 6 in top_doc_ids or 8 in top_doc_ids, "حداقل یکی از Doc6 یا Doc8 باید در نتایج بالا باشد"


def test_book_and_learning_query(real_docs, real_inverted_index):
    """پرس‌وجو درباره کتاب و یادگیری باید Doc2 را اولویت دهد"""
    vsm = VectorSpaceModel(real_docs, real_inverted_index, use_stemming=False)
    results = vsm.search("book reading learn knowledge", top_k=3)

    assert results[0][0] == 2, "Doc2 (Books) باید رتبه اول یا دوم باشد"


def test_nature_and_weather_query(real_docs, real_inverted_index):
    """پرس‌وجو درباره طبیعت و آب‌وهوا باید Doc1 و Doc5 را بالا بیاورد"""
    vsm = VectorSpaceModel(real_docs, real_inverted_index, use_stemming=False)
    results = vsm.search("sun weather flower bird walk", top_k=4)

    top_doc_ids = [doc_id for doc_id, _ in results[:3]]
    assert 1 in top_doc_ids or 5 in top_doc_ids, "Doc1 یا Doc5 باید در نتایج بالا باشد"


# def test_animal_related_query(real_docs, real_inverted_index):
#     """پرس‌وجو ساده درباره حیوانات باید Doc10 را بیاورد"""
#     vsm = VectorSpaceModel(real_docs, real_inverted_index, use_stemming=True)
#     results = vsm.search("animal animals pet pets", top_k=5)
#
#     assert len(results) > 0, f"نتایج خالی است. پرس‌وجو: animal animals pet pets"
#
#     top_doc_ids = [doc_id for doc_id, _ in results[:3]]
#     assert 10 in top_doc_ids, f"Doc10 باید در ۳ تای اول باشد. نتایج: {top_doc_ids}"