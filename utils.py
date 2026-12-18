"""Допоміжні функції проєкту."""


def extract_text(content) -> str:
    """Витягнути звичайний текст з відповіді LLM.

    Gemini 3 може повертати content як рядок або як список частин
    ([{'type': 'text', 'text': '...'}, ...]). Функція обробляє обидва випадки.
    """
    # Випадок 1: вже звичайний рядок
    if isinstance(content, str):
        return content

    # Випадок 2: список частин — збираємо лише текстові
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and part.get("type") == "text":
            parts.append(part.get("text", ""))
    return "".join(parts)