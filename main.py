# main.py
# نسخه v5.0.0 – سامانه جستجوی کامل (CLI) + رفع مشکل encoding ویندوز

import argparse
import sys
import os

# حل مشکل encoding فارسی در ویندوز (برای print و subprocess در pytest)
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

from src.utils import read_documents, load_pickle
from src.vector_space import VectorSpaceModel
import config


def parse_arguments():
    parser = argparse.ArgumentParser(description="سامانه ساده بازیابی اطلاعات متنی (IR Project)")
    parser.add_argument("-q", "--query", type=str, required=True,
                        help="عبارت جستجو (پرس‌وجو)")
    parser.add_argument("-k", "--topk", type=int, default=10,
                        help="تعداد نتایج برتر برای نمایش (پیش‌فرض: 10)")
    parser.add_argument("-s", "--stem", action="store_true",
                        help="استفاده از stemming (Porter) در پیش‌پردازش")
    parser.add_argument("-c", "--compressed", action="store_true",
                        help="استفاده از نمایه فشرده‌شده (Gap Encoding)")
    parser.add_argument("--docs-dir", type=str, default=config.DATA_DIR,
                        help="مسیر پوشه اسناد (پیش‌فرض: data)")
    return parser.parse_args()


def main():
    args = parse_arguments()

    print("=== سامانه جستجوی متنی (IR Project v5.0.0) ===")
    print(f"پرس‌وجو          : {args.query}")
    print(f"تعداد نتایج     : {args.topk}")
    print(f"Stemming فعال    : {'بله' if args.stem else 'خیر'}")
    print(f"نمایه فشرده     : {'بله' if args.compressed else 'خیر'}")
    print(f"مسیر اسناد      : {args.docs_dir}\n")

    # بارگذاری اسناد
    docs = read_documents(args.docs_dir)
    if not docs:
        print("خطا: هیچ سندی در مسیر مشخص‌شده یافت نشد.")
        sys.exit(1)

    # انتخاب نمایه
    if args.compressed:
        index_path = "compressed_index.pkl"
        index = load_pickle(index_path)
        if index is None:
            print(f"خطا: فایل {index_path} یافت نشد.")
            sys.exit(1)
        print("→ استفاده از نمایه فشرده")
    else:
        index_path = "inverted_index.pkl"
        index = load_pickle(index_path)
        if index is None:
            print(f"خطا: فایل {index_path} یافت نشد.")
            sys.exit(1)
        print("→ استفاده از نمایه معمولی")

    # ساخت مدل
    vsm = VectorSpaceModel(
        docs=docs,
        inverted_index=index,
        use_stemming=args.stem
    )

    # جستجو
    results = vsm.search(args.query, top_k=args.topk)

    print("\n" + "═"*80)
    print(f"نتایج برتر برای: «{args.query}»")
    print("═"*80)

    if not results:
        print("هیچ سندی با امتیاز مثبت یافت نشد.")
        return

    for rank, (doc_id, score) in enumerate(results, 1):
        snippet = docs[doc_id][:220].replace("\n", " ").strip()
        if len(snippet) > 217:
            snippet = snippet[:217] + "..."
        print(f" {rank:2d}.  doc{doc_id:4d}    امتیاز: {score:>6.4f}")
        print(f"      {snippet}")
        print("─"*80)


if __name__ == "__main__":
    main()