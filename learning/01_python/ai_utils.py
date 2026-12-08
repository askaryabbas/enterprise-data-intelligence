def count_words(text: str) -> int:
    return len(text.split())


def normalize_text(text: str) -> str:
    return text.strip().lower()


MODEL_NAME = "qwen2.5:7b"
