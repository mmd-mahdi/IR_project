# main.py
# نسخه v5.0.0 ── سامانه جستجوی کامل (CLI)

import argparse
import sys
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
    print(f"پرس‌وجو: {args.query}")
    print(f"تعداد نتایج درخواستی: {args.topk}")
    print(f"stemming فعال: {'بله' if args.stem else 'خیر'}")
    print(f"نمایه فشرده: {'بله' if args.compressed else 'خیر'}\n")

    # بارگذاری اسناد
    docs = read_documents(args.docs_dir)
    if not docs:
        print("خطا: هیچ سندی در مسیر مشخص‌شده یافت نشد.")
        sys.exit(1)

    # انتخاب نمایه مناسب
    if args.compressed:
        index = load_pickle("compressed_index.pkl")
        if not index:
            print("خطا: فایل نمایه فشرده یافت نشد. ابتدا باید ساخته شود.")
            sys.exit(1)
        print("→ استفاده از نمایه فشرده‌شده")
    else:
        index = load_pickle("inverted_index.pkl")
        if not index:
            print("خطا: فایل نمایه معکوس یافت نشد.")
            sys.exit(1)
        print("→ استفاده از نمایه معمولی")

    # ساخت مدل فضای برداری
    vsm = VectorSpaceModel(
        docs=docs,
        inverted_index=index,
        use_stemming=args.stem
    )

    # اجرای جستجو
    results = vsm.search(args.query, top_k=args.topk)

    print("\n" + "="*70)
    print(f"نتایج برتر برای پرس‌وجو: «{args.query}»")
    print("="*70)

    if not results:
        print("هیچ سندی با امتیاز مثبت یافت نشد.")
        return

    for rank, (doc_id, score) in enumerate(results, 1):
        snippet = docs[doc_id][:220].replace("\n", " ").strip()
        if len(snippet) > 220:
            snippet = snippet[:217] + "..."
        print(f" {rank:2d}.  doc{doc_id:4d}    امتیاز: {score:>6.4f}")
        print(f"      {snippet}")
        print("-"*70)


if __name__ == "__main__":
    main()