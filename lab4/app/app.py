"""
Локальний репетитор — чат, який простими словами пояснює терміни з курсу
"Системи штучного інтелекту". Працює повністю офлайн на моєму ноутбуці:
модель qwen3:4b-q4_K_M запущена в Ollama, програма звертається до неї
через OpenAI-сумісний API (http://localhost:11434/v1).

ЯК ЗАПУСТИТИ (детальніше — у README.md):
    1. Встановити Ollama і завантажити модель:   ollama pull qwen3:4b-q4_K_M
    2. Встановити бібліотеки:                     py -m pip install -r requirements.txt
    3. Запустити:                                 py app.py
       Браузер відкриється сам (http://127.0.0.1:7860).

Параметри командного рядка (необов'язкові):
    --model     назва моделі в Ollama   (за замовчуванням qwen3:4b-q4_K_M)
    --base-url  адреса API              (за замовчуванням http://localhost:11434/v1)
    --timeout   скільки секунд чекати відповідь сервера (за замовчуванням 60)
"""

import argparse
import time

import gradio as gr
from openai import (APIConnectionError, APIStatusError, APITimeoutError,
                    NotFoundError, OpenAI)

# ---------------------------------------------------------------------------
# Параметри генерації (обґрунтування — у README.md і в звіті, розділ 1.6)
# ---------------------------------------------------------------------------
TEMPERATURE = 0.3        # пояснення мають бути точними й стабільними, але не "дерев'яними"
MAX_TOKENS = 500         # ~40 с при 11.8 tok/s — довше чекати незручно; на пояснення вистачає
CONTEXT_TOKENS = 4096    # контекст Ollama за замовчуванням; KV-кеш 4096 токенів ≈ 0.6 GB
HISTORY_BUDGET = 2500    # скільки токенів історії лишаємо (решта — системний промпт + відповідь)

SYSTEM_PROMPT = (
    "Ти — доброзичливий репетитор для студентки, яка вивчає курс «Системи штучного інтелекту». "
    "Пояснюй терміни простими словами, українською мовою, коротко (до 6–8 речень), "
    "з одним життєвим прикладом. Якщо не знаєш точної відповіді — чесно скажи, що не впевнений, "
    "а не вигадуй."
)


# ---------------------------------------------------------------------------
# Словничок термінів з лекцій. Під час тестування модель вигадала, що TTFT —
# це "Time to First Useful Feature". Щоб такого не було, якщо в питанні є
# термін зі словника, ми підкладаємо моделі правильне визначення (найпростіший RAG).
# ---------------------------------------------------------------------------
GLOSSARY = {
    ("ttft", "time to first token"): "TTFT (time to first token) — час від надсилання запиту до появи першого токена відповіді. Показує, скільки користувач чекає, поки модель почне писати.",
    ("tpot", "itl"): "TPOT / ITL — середній час між сусідніми токенами відповіді; з нього рахують швидкість генерації для одного користувача (токенів/с).",
    ("throughput",): "Throughput — скільки токенів за секунду сервер генерує для всіх користувачів разом.",
    ("квантиз", "quantiz"): "Квантизація — зберігання ваг моделі меншою кількістю біт (наприклад, 4 чи 8 замість 16). Модель займає менше пам'яті й часто працює швидше, але може трохи втратити якість; на 2 бітах зазвичай ламається.",
    ("lora",): "LoRA — спосіб донавчання, коли ваги моделі заморожують, а тренують лише маленькі додаткові матриці-адаптери низького рангу r. Потрібно набагато менше пам'яті, ніж для повного донавчання.",
    ("qlora",): "QLoRA — LoRA, де заморожені ваги моделі зберігаються в 4-бітному форматі NF4, а адаптери LoRA тренуються у звичайній точності.",
    ("rag",): "RAG (генерація, доповнена пошуком) — система спершу шукає потрібні фрагменти в документах, а потім передає їх моделі разом із питанням, щоб відповідь спиралась на ці документи.",
    ("ембединг", "embedding"): "Ембединг — вектор чисел фіксованої довжини, що описує зміст слова, речення чи документа; схожі за змістом тексти мають близькі вектори.",
    ("bpe", "byte pair"): "BPE (Byte Pair Encoding) — алгоритм токенізації: починає з окремих символів і послідовно об'єднує найчастіші пари в нові токени, доки словник не досягне потрібного розміру.",
    ("перплекс", "perplexity"): "Перплексія — метрика того, наскільки модель «здивована» текстом: це експонента від середньої похибки передбачення наступного токена. Менше — краще.",
    ("top-p", "top p", "nucleus"): "Top-p sampling — модель обирає наступний токен лише серед найменшої групи найімовірніших токенів, сумарна ймовірність яких не менша за p.",
    ("температур", "temperature"): "Temperature — параметр генерації: логіти діляться на T перед softmax. Низька температура — передбачуваніші відповіді, висока — різноманітніші й ризикованіші.",
    ("kv-кеш", "kv кеш", "kv cache", "kv-cache"): "KV-кеш — збережені ключі й значення уваги для вже оброблених токенів, щоб не рахувати їх заново; займає пам'ять пропорційно довжині контексту.",
    ("moe", "mixture of experts"): "MoE (суміш експертів) — модель, у якій для кожного токена працює лише частина параметрів («експертів»). Пам'ять оцінюють за загальною кількістю параметрів, а швидкість — за кількістю активних.",
    ("gguf",): "GGUF — формат файлу з вагами моделі для llama.cpp та Ollama; часто містить уже квантизовані ваги (наприклад, Q4_K_M).",
    ("bf16", "bfloat"): "BF16 — 16-бітний формат чисел з таким самим діапазоном експоненти, як у FP32, тому великі значення не переповнюються; через це він став стандартом для LLM.",
}


def glossary_hints(text: str) -> str:
    low = text.lower()
    found = [definition for keys, definition in GLOSSARY.items() if any(k in low for k in keys)]
    if not found:
        return ""
    return ("\n\nДовідка з лекцій курсу (спирайся на неї, не вигадуй інших розшифровок):\n- "
            + "\n- ".join(found))


def parse_args():
    p = argparse.ArgumentParser(description="Локальний репетитор на Ollama")
    p.add_argument("--model", default="qwen3:4b-q4_K_M")
    p.add_argument("--base-url", default="http://localhost:11434/v1")
    p.add_argument("--timeout", type=float, default=60.0)
    return p.parse_args()


ARGS = parse_args()
client = OpenAI(base_url=ARGS.base_url, api_key="local", timeout=ARGS.timeout, max_retries=0)


def approx_tokens(text: str) -> int:
    """Груба оцінка: для українського тексту в Qwen ~3 символи на токен."""
    return len(text) // 3 + 1


def clean_bot_text(text: str) -> str:
    """Прибирає з відповіді службові рядки програми (час, попередження), щоб модель їх не копіювала.
    Під час тестування модель почала дописувати власні вигадані "⏱ 9.0 с · qwen3:1.7b"."""
    text = text.split("\n\n<sub>⏱")[0]
    text = text.split("\n\n_✂️")[0]
    text = text.split("\n\n_⚠️")[0]
    return text.strip()


def history_to_messages(history):
    """Gradio віддає історію або як [{"role","content"}], або як [[user, bot]] — підтримуємо обидва."""
    msgs = []
    for item in history:
        if isinstance(item, dict):
            role, content = item["role"], str(item["content"])
        else:
            user, bot = item
            msgs.append({"role": "user", "content": str(user)})
            if not bot:
                continue
            role, content = "assistant", str(bot)
        if role == "assistant":
            content = clean_bot_text(content)
            if content.startswith(("❌", "⏳", "⚠️")):   # повідомлення про помилки моделі не потрібні
                continue
        msgs.append({"role": role, "content": content})
    return msgs


def trim_history(msgs):
    """Залишаємо лише останні повідомлення, які влазять у HISTORY_BUDGET токенів."""
    kept, total = [], 0
    for m in reversed(msgs):
        total += approx_tokens(m["content"])
        if total > HISTORY_BUDGET:
            break
        kept.append(m)
    return list(reversed(kept))


def check_server():
    """Перевірка при відкритті сторінки: чи працює Ollama і чи є потрібна модель."""
    try:
        names = [m.id for m in client.models.list().data]
    except APIConnectionError:
        return ("❌ **Сервер Ollama не запущений.** Відкрийте програму Ollama "
                "(або виконайте в cmd `ollama serve`) і оновіть сторінку.")
    except Exception as e:
        return f"❌ Не вдалося перевірити сервер: `{type(e).__name__}: {e}`"
    if ARGS.model not in names:
        return (f"⚠️ Ollama працює, але моделі `{ARGS.model}` немає. "
                f"Виконайте `ollama pull {ARGS.model}`. Доступні: {', '.join(names) or 'жодної'}")
    return f"✅ Ollama працює, модель `{ARGS.model}` на місці. Можна питати!"


def respond(message, history):
    if not message or not message.strip():
        yield "⚠️ Напишіть питання — порожнє повідомлення моделі не відправляю."
        return

    messages = [{"role": "system", "content": SYSTEM_PROMPT + glossary_hints(message)}]
    messages += trim_history(history_to_messages(history))
    messages.append({"role": "user", "content": message.strip()})

    yield "⏳ Модель думає…"  # індикатор, поки не прийшов перший токен
    start = time.perf_counter()
    answer = ""
    try:
        stream = client.chat.completions.create(
            model=ARGS.model,
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=True,
            reasoning_effort="none",   # без "роздумів": відповідь починається одразу
        )
        finish = None
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content or ""
            answer += delta
            finish = chunk.choices[0].finish_reason or finish
            if answer:
                yield answer
    except APITimeoutError:
        yield (answer + "\n\n" if answer else "") + (
            f"❌ **Сервер не відповів за {ARGS.timeout:.0f} с (таймаут).** "
            "Можливо, модель ще завантажується в пам'ять або комп'ютер перевантажений — спробуйте ще раз.")
        return
    except APIConnectionError:
        yield "❌ **Не вдалося підключитися до Ollama.** Перевірте, що програма Ollama запущена, і спробуйте ще раз."
        return
    except NotFoundError:
        yield f"❌ **Модель `{ARGS.model}` не знайдена.** Виконайте в cmd: `ollama pull {ARGS.model}`"
        return
    except APIStatusError as e:
        yield f"❌ **Сервер повернув помилку {e.status_code}:** {e.message}"
        return

    # Перевірка, що відповідь нормальна
    if not answer.strip():
        yield "❌ **Модель повернула порожню відповідь.** Спробуйте переформулювати питання."
        return
    if "<think>" in answer or "</think>" in answer:
        answer = answer.split("</think>")[-1].strip()
        answer += "\n\n_⚠️ Модель почала «міркувати» вголос — службовий текст прибрано._"
    if finish == "length":
        answer += f"\n\n_✂️ Відповідь обрізано на ліміті {MAX_TOKENS} токенів. Попросіть «продовж» або «коротше»._"

    answer += f"\n\n<sub>⏱ {time.perf_counter() - start:.1f} с · {ARGS.model}</sub>"
    yield answer


with gr.Blocks(title="Локальний репетитор") as demo:
    gr.Markdown(
        "# 🎓 Локальний репетитор з AI\n"
        "Пояснює терміни з курсу «Системи штучного інтелекту» простими словами. "
        "Працює **без інтернету** — модель запущена на цьому ноутбуці через Ollama.\n\n"
        f"Модель: `{ARGS.model}` · temperature={TEMPERATURE} · max_tokens={MAX_TOKENS} · контекст {CONTEXT_TOKENS} токенів"
    )
    status = gr.Markdown("_Перевіряю сервер…_")
    gr.ChatInterface(
        respond,
        examples=["Що таке квантизація?", "Поясни, що таке TTFT", "Чим LoRA відрізняється від повного донавчання?"],
    )
    demo.load(check_server, outputs=status)


if __name__ == "__main__":
    demo.launch(inbrowser=True)
