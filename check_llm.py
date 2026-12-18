"""Перевірка підключення до Gemini (з діагностикою)."""
import os
import time
from utils import extract_text
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

print("1. Старт, імпортую бібліотеки...")
t = time.monotonic()

print(f"2. Імпорт зайняв {time.monotonic() - t:.1f} с")

load_dotenv()
key = os.getenv("GOOGLE_API_KEY")
model = os.getenv("GEMINI_MODEL")
# Показуємо лише початок ключа, щоб перевірити, що .env прочитався
print(f"3. Ключ: {key[:6] + '...' if key else 'НЕ ЗНАЙДЕНО'}, модель: {model}")

llm = ChatGoogleGenerativeAI(
    model=model,
    # thinking_level="low",  # менше «думання» перед відповіддю → швидше
    timeout=120,           # даємо до 2 хвилин
    max_retries=0,         # як і раніше: помилку показувати одразу
)

print("4. Надсилаю запит...")
t = time.monotonic()
response = llm.invoke("Say hello in 3 words")
print(f"5. Відповідь за {time.monotonic() - t:.1f} с: {extract_text(response.content)}")
