import math
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from src.preprocessing import preprocess_text


class VectorSpaceModel:
    def __init__(self, docs: Dict[int, str], inverted_index: Dict[str, List[int]], use_stemming: bool = False):
        self.docs = docs
        self.inverted_index = inverted_index
        self.use_stemming = use_stemming
        self.N = len(docs)  # تعداد کل اسناد

        # محاسبه‌های یک‌بار مصرف
        self.doc_lengths = {}  # طول برداری هر سند (برای نرمال‌سازی cosine)
        self.term_idf = {}  # IDF هر term
        self.tf_cache = defaultdict(dict)  # tf[doc_id][term]

        self._precompute_idf()
        self._precompute_tf_and_lengths()

    def _precompute_idf(self):
        """محاسبه IDF برای همه termها"""
        for term, doc_list in self.inverted_index.items():
            df = len(doc_list)
            self.term_idf[term] = math.log(self.N / (df + 1)) + 1  # smooth IDF

    def _precompute_tf_and_lengths(self):
        """محاسبه TF هر term در هر سند + طول برداری سند"""
        for doc_id, text in self.docs.items():
            tokens = preprocess_text(text, stem=self.use_stemming)
            term_count = Counter(tokens)
            vec_len_sq = 0.0

            for term, tf_raw in term_count.items():
                if term in self.term_idf:
                    tf = 1 + math.log(tf_raw) if tf_raw > 0 else 0  # log-normalized TF
                    self.tf_cache[doc_id][term] = tf
                    vec_len_sq += (tf * self.term_idf[term]) ** 2

            self.doc_lengths[doc_id] = math.sqrt(vec_len_sq) if vec_len_sq > 0 else 1.0

    def query_to_vector(self, query: str) -> Dict[str, float]:
        """تبدیل پرس‌وجو به بردار TF-IDF"""
        tokens = preprocess_text(query, stem=self.use_stemming)
        term_count = Counter(tokens)
        q_vector = {}

        q_len_sq = 0.0
        for term, qf in term_count.items():
            if term in self.term_idf:
                tf = 1 + math.log(qf) if qf > 0 else 0
                weight = tf * self.term_idf[term]
                q_vector[term] = weight
                q_len_sq += weight ** 2

        q_length = math.sqrt(q_len_sq) if q_len_sq > 0 else 1.0

        # نرمال‌سازی پرس‌وجو
        for term in q_vector:
            q_vector[term] /= q_length

        return q_vector

    def cosine_similarity(self, q_vector: Dict[str, float], doc_id: int) -> float:
        """محاسبه cosine بین پرس‌وجو و یک سند"""
        if self.doc_lengths[doc_id] == 0:
            return 0.0

        dot_product = 0.0
        for term, q_weight in q_vector.items():
            tf = self.tf_cache[doc_id].get(term, 0.0)
            d_weight = tf * self.term_idf.get(term, 0.0)
            dot_product += q_weight * d_weight

        return dot_product / self.doc_lengths[doc_id]

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """جستجو و بازگشت Top-k سند مرتب‌شده"""
        if not query.strip():
            return []

        q_vector = self.query_to_vector(query)

        scores = []
        for doc_id in self.docs:
            if self.doc_lengths[doc_id] > 0:
                sim = self.cosine_similarity(q_vector, doc_id)
                if sim > 0:
                    scores.append((doc_id, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]