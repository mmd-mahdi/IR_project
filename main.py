# main.py
# نسخه v6.1.0 – CLI ساده فقط با -q + تمام تنظیمات از config.py
import os
import sys
import argparse
from src.utils import read_documents, load_pickle, save_pickle
from src.vector_space import VectorSpaceModel
from src.query_expansion import expand_query_by_weighting
import config


def parse_arguments():
    parser = argparse.ArgumentParser(description="سامانه بازیابی اطلاعات متنی (IR Project)")
    parser.add_argument("-q", "--query", type=str, required=True,
                        help="عبارت جستجو (مثال: python main.py -q \"animal\")")
    return parser.parse_args()


def load_or_build_index(docs, use_compressed: bool) -> dict:
    if use_compressed:
        path = config.COMPRESSED_INDEX_FILE
        if os.path.exists(path):
            print(f"→ بارگذاری نمایه فشرده: {path}")
            return load_pickle(path)

        print("فایل فشرده وجود ندارد → ساخت خودکار...")
        from src.inverted_index import build_inverted_index
        from src.compression import build_compressed_index
        inv = build_inverted_index(docs, use_stemming=False)
        comp = build_compressed_index(inv)
        save_pickle(comp, path)
        print(f"✓ نمایه فشرده ذخیره شد: {path}")
        return comp
    else:
        path = config.INVERTED_INDEX_FILE
        if os.path.exists(path):
            print(f"→ بارگذاری نمایه معمولی: {path}")
            return load_pickle(path)

        print("فایل نمایه معمولی وجود ندارد → ساخت خودکار...")
        from src.inverted_index import build_inverted_index
        index = build_inverted_index(docs, use_stemming=False)
        save_pickle(index, path)
        print(f"✓ نمایه معمولی ذخیره شد: {path}")
        return index


def main():
    args = parse_arguments()
    query = args.query.strip()

    print("═" * 70)
    print(" سامانه بازیابی اطلاعات متنی – پروژه پایانی درس IR ")
    print("═" * 70)
    print(f"پرس‌وجو              : {query}")
    print(f"تعداد نتایج         : {config.DEFAULT_TOP_K}")
    print(f"Stemming             : {'فعال' if config.DEFAULT_STEM else 'غیرفعال'}")
    print(f"نمایه فشرده         : {'فعال' if config.DEFAULT_COMPRESSED else 'غیرفعال'}")
    print(f"افزایش وزن ترم‌ها   : ×{config.DEFAULT_EXPAND_WEIGHT if config.DEFAULT_EXPAND_WEIGHT > 0 else 'خاموش'}")
    print("═" * 70 + "\n")

    docs = read_documents(config.DATA_DIR)
    if not docs:
        print("خطا: هیچ سندی در پوشه data یافت نشد.")
        sys.exit(1)

    index = load_or_build_index(docs, config.DEFAULT_COMPRESSED)

    # گسترش پرس‌وجو (اگر فعال باشد)
    search_query = query
    if config.DEFAULT_EXPAND_WEIGHT > 0:
        expanded = expand_query_by_weighting(query, repeat_key_terms=config.DEFAULT_EXPAND_WEIGHT)
        print(f"پرس‌وجوی اصلی          : {query}")
        print(f"پرس‌وجوی گسترش‌یافته   : {expanded}")
        search_query = expanded

    vsm = VectorSpaceModel(docs=docs, inverted_index=index, use_stemming=config.DEFAULT_STEM)
    results = vsm.search(search_query, top_k=config.DEFAULT_TOP_K)

    print("\n" + "═" * 80)
    print(f"نتایج برتر (Top-{config.DEFAULT_TOP_K})")
    print("═" * 80)

    if not results:
        print("هیچ سندی با امتیاز مثبت یافت نشد.")
        return

    for rank, (doc_id, score) in enumerate(results, 1):
        snippet = docs[doc_id][:240].replace("\n", " ").strip()
        if len(snippet) > 237:
            snippet = snippet[:237] + "..."
        print(f" {rank:2d}.  doc{doc_id:4d}     امتیاز: {score:>7.5f}")
        print(f"       {snippet}")
        print("─" * 80)


if __name__ == "__main__":
    main()