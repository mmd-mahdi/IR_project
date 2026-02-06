from src.preprocessing import preprocess_text

def test_preprocessing_basic():
    text = "Hello, World! This is a TEST 123."
    tokens = preprocess_text(text)
    assert tokens == ["hello", "world", "this", "is", "a", "test", "123"]

def test_preprocessing_empty():
    assert preprocess_text("") == []
    assert preprocess_text("!!!???") == []

def test_preprocessing_persian_numbers():
    text = "Price: $99.99 in 2024!"
    tokens = preprocess_text(text)
    assert "99" in tokens and "2024" in tokens