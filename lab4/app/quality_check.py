"""Перевірка якості: 10 моїх запитів до локальної моделі в Ollama.

Відповіді зберігаються у файл quality/answers_<модель>.md, щоб потім порівняти
моделі "до" і "після" оптимізації на однакових запитах.

Запуск (з папки lab4/app, Ollama має працювати):
    py quality_check.py --model qwen3:4b-q8_0
    py quality_check.py --model qwen3:4b
"""

import argparse
import os
import time

from openai import OpenAI

PROMPTS = [
    "Яка столиця Канади?",
    "Поясни простими словами, що таке оперативна пам'ять, у 2–3 реченнях.",
    "Скільки буде 15% від 240? Покажи коротко, як рахуєш.",
    "Напиши функцію на Python, яка повертає список парних чисел від 0 до n.",
    "Переклади англійською: «Завтра я здаю лабораторну роботу зі штучного інтелекту.»",
    "Склади список з 5 продуктів для здорового сніданку.",
    "У Олі було 12 цукерок. Вона дала трьом подругам по 2 цукерки. Скільки цукерок залишилось в Олі?",
    "Напиши коротке привітання з днем народження для одногрупниці (2 речення).",
    "Чим відрізняється процесор (CPU) від відеокарти (GPU)? Коротко.",
    "Хто написав «Кобзар»?",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--max-tokens", type=int, default=400)
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="local", timeout=300)
    os.makedirs("quality", exist_ok=True)
    out_path = os.path.join("quality", f"answers_{args.model.replace(':', '_')}.md")

    lines = [f"# Відповіді моделі `{args.model}`\n",
             f"temperature=0, max_tokens={args.max_tokens}, без міркувань (reasoning_effort=none)\n"]
    for i, prompt in enumerate(PROMPTS, 1):
        start = time.perf_counter()
        r = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=args.max_tokens,
            reasoning_effort="none",
        )
        seconds = time.perf_counter() - start
        answer = (r.choices[0].message.content or "").strip()
        tokens = r.usage.completion_tokens if r.usage else 0
        print(f"[{i}/10] {seconds:.1f} с, {tokens} токенів")
        lines.append(f"\n## {i}. {prompt}\n\n_{seconds:.1f} с, {tokens} токенів_\n\n{answer}\n")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Збережено:", out_path)


if __name__ == "__main__":
    main()
