from src.preprocessing import preprocess_text

def test_preprocessing_basic():
    text = "Hello, World! This is a TEST 123."
    tokens = preprocess_text(text)
    expected = ["hello", "world", "this", "is", "a", "test", "123"]
    assert tokens == expected, f"Expected {expected}, got {tokens}"

def test_preprocessing_empty():
    assert preprocess_text("") == []
    assert preprocess_text("!!!??? .. --") == []

def test_preprocessing_numbers_and_dates():
    text = "Price: $99.99 in 2024! Order #2024-05-12."
    tokens = preprocess_text(text)
    assert "99.99" in tokens, "اعشاری باید حفظ شود"
    assert "2024" in tokens, "سال باید باشد"
    assert "2024-05-12" in tokens, "تاریخ با خط تیره باید حفظ شود"
    assert "$" not in tokens and "!" not in tokens