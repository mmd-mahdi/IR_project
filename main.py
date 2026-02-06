# main.py
# نسخه نهایی و بهینه‌شده – v6.0.0 (Query Expansion با افزایش وزن + خودکارسازی فشرده‌سازی)

import argparse
import sys
import os
from typing import Dict

# حل مشکل encoding فارسی در ویندوز
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

from src.utils import read_documents, load_pickle, save_pickle
from src.vector_space import VectorSpaceModel
from src.query_expansion import expand_query_by_weighting
import config


def parse_arguments():
    parser = argparse.ArgumentParser(description="سامانه بازیابی اطلاعات متنی (IR Project)")
    parser.add_argument("-q", "--query", type=str, required=True, help="عبارت جستجو")
    parser.add_argument("-k", "--topk", type=int, default=10, help="تعداد نتایج برتر")
    parser.add_argument("-s", "--stem", action="store_true", help="فعال کردن stemming")
    parser.add_argument("-c", "--compressed", action="store_true", help="استفاده از نمایه فشرده")
    parser.add_argument("--expand-weight", type=int, default=0, help="تکرار ترم‌های کلیدی (0 = خاموش)")
    parser.add_argument("--docs-dir", type=str, default=config.DATA_DIR, help="مسیر پوشه اسناد")
    return parser.parse_args()


def load_or_build_index(docs: Dict[int, str], compressed: bool) -> Dict:
    """بارگذاری یا ساخت خودکار نمایه (معمولی یا فشرده)"""
    if compressed:
        path = "compressed_index.pkl"
        if os.path.exists(path):
            print(f"→ بارگذاری نمایه فشرده‌شده: {path}")
            return load_pickle(path)
        else:
            print("فایل فشرده وجود ندارد → در حال ساخت خودکار...")
            from src.inverted_index import build_inverted_index
            from src.compression import build_compressed_index
            inv_index = build_inverted_index(docs, use_stemming=False)
            comp_index = build_compressed_index(inv_index)
            save_pickle(comp_index, path)
            print(f"✓ فایل {path} ساخته و ذخیره شد.")
            return comp_index
    else:
        path = "inverted_index.pkl"
        if os.path.exists(path):
            print(f"→ بارگذاری نمایه معمولی: {path}")
            return load_pickle(path)
        else:
            print("فایل نمایه معمولی وجود ندارد → در حال ساخت...")
            from src.inverted_index import build_inverted_index
            index = build_inverted_index(docs, use_stemming=False)
            save_pickle(index, path)
            print(f"✓ فایل {path} ساخته شد.")
            return index


def main():
    args = parse_arguments()

    print("═" * 75)
    print(" سامانه بازیابی اطلاعات متنی – پروژه پایانی درس IR ")
    print("═" * 75)
    print(f"پرس‌وجو              : {args.query}")
    print(f"تعداد نتایج         : {args.topk}")
    print(f"Stemming فعال        : {'بله' if args.stem else 'خیر'}")
    print(f"نمایه فشرده         : {'بله' if args.compressed else 'خیر'}")
    print(f"افزایش وزن ترم‌ها   : ×{args.expand_weight if args.expand_weight > 0 else 'خاموش'}")
    print("═" * 75 + "\n")

    # بارگذاری اسناد
    docs = read_documents(args.docs_dir)
    if not docs:
        print("خطا: هیچ سندی یافت نشد.")
        sys.exit(1)

    print(f"تعداد اسناد بارگذاری‌شده: {len(docs)}\n")

    # بارگذاری/ساخت نمایه
    index = load_or_build_index(docs, args.compressed)

    # گسترش پرس‌وجو (افزایش وزن)
    search_query = args.query
    if args.expand_weight > 0:
        expanded = expand_query_by_weighting(args.query, repeat_key_terms=args.expand_weight)
        print(f"پرس‌وجوی اصلی          : {args.query}")
        print(f"پرس‌وجوی گسترش‌یافته   : {expanded}")
        print("─" * 75)
        search_query = expanded

    # ساخت مدل و جستجو
    vsm = VectorSpaceModel(docs=docs, inverted_index=index, use_stemming=args.stem)
    results = vsm.search(search_query, top_k=args.topk)

    # نمایش نتایج
    print("\n" + "═" * 80)
    print(f"نتایج برتر (Top-{args.topk}) برای: «{args.query}»")
    if args.expand_weight > 0:
        print(f"   (با گسترش وزن ×{args.expand_weight})")
    print("═" * 80)

    if not results:
        print("هیچ سندی یافت نشد.")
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