import os
import pickle
from pathlib import Path

def read_documents(data_dir="data"):
    docs = {}
    path = Path(data_dir)
    for i, file in enumerate(sorted(path.glob("*.txt"))):
        with open(file, "r", encoding="utf-8") as f:
            docs[i] = f.read()
    return docs

def save_pickle(obj, filename):
    with open(filename, "wb") as f:
        pickle.dump(obj, f)

def load_pickle(filename):
    if os.path.exists(filename):
        with open(filename, "rb") as f:
            return pickle.load(f)
    return None