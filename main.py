from src.utils import read_documents
import config

print("=== IR Project v0.1.0 ===")
docs = read_documents(config.DATA_DIR)
print(f"تعداد اسناد خوانده شده: {len(docs)}")
for doc_id, text in list(docs.items())[:3]:
    print(f"doc{doc_id}: {text[:100]}...")