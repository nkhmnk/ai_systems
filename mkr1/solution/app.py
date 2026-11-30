#!/usr/bin/env python3
"""
Веб-інтерфейс (Gradio) для Lab Compliance Checker.

Запуск:
    python app.py
Після запуску відкрийте в браузері адресу, яку виведе консоль (зазвичай http://127.0.0.1:7860).

Список лабораторних підтягується автоматично зі змісту курсу (llms.txt),
а поруч з кожною показується дедлайн і чи є вже папка labN у репозиторії.
"""

import csv

import gradio as gr

from checker import (COURSE_SITE, DEFAULT_MODEL, DEFAULT_REPO, LOG_PATH,
                     discover_labs, repo_lab_folders, run_check)

HISTORY_COLUMNS = ["timestamp", "lab", "model", "duration_sec", "prompt_tokens", "output_tokens",
                   "done", "partial", "missing", "missing_files", "errors_found"]


def load_history():
    if not LOG_PATH.exists():
        return []
    with open(LOG_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows.reverse()  # найновіші зверху
    return [[r.get(c, "") for c in HISTORY_COLUMNS] for r in rows]


def lab_choices(course_site, repo):
    """Будує список лаб для випадаючого меню: назва, дедлайн, чи є в репозиторії."""
    labs = discover_labs((course_site or COURSE_SITE).strip())
    try:
        in_repo = repo_lab_folders((repo or DEFAULT_REPO).strip())
    except Exception:
        in_repo = set()
    choices = []
    for n, info in labs.items():
        mark = "✅ є в репо" if n in in_repo else "⛔ ще нема в репо"
        dl = f" · дедлайн {info['deadline']}" if info.get("deadline") else ""
        choices.append((f"{info['title']}{dl} · {mark}", n))
    # за замовчуванням — остання лаба, яка вже є в репозиторії
    default = max(in_repo & set(labs), default=next(iter(labs), None))
    status = f"Знайдено лаб у курсі: {len(labs)} · у репозиторії `{repo}`: {sorted(in_repo) or 'жодної'}"
    return gr.update(choices=choices, value=default), status


def check(course_site, repo, lab, branch, model, api_key, progress=gr.Progress()):
    repo = (repo or "").strip()
    if "/" not in repo:
        return "⚠️ Вкажіть репозиторій у форматі `owner/name`, напр. `nkhmnk/ai_systems`.", None, load_history()
    if lab is None:
        return "⚠️ Оберіть лабораторну зі списку.", None, load_history()

    steps = []

    def log(msg):
        steps.append(msg)
        progress(min(len(steps) / 5, 0.95), desc=msg.strip())

    try:
        report, out_path = run_check(
            lab=int(lab),
            repo=repo,
            branch=(branch or "main").strip(),
            model=(model or DEFAULT_MODEL).strip(),
            api_key=(api_key or "").strip() or None,
            course_site=(course_site or COURSE_SITE).strip(),
            log=log,
        )
    except Exception as e:  # показуємо помилку в інтерфейсі, а не валимо застосунок
        return f"❌ **Помилка:** `{type(e).__name__}: {e}`", None, load_history()

    return report, (str(out_path) if out_path else None), load_history()


with gr.Blocks(title="Lab Compliance Checker") as demo:
    gr.Markdown(
        "# 🧾 Перевірка лабораторної перед здачею\n"
        "Обери лабораторну і натисни **Перевірити**. Інструмент візьме вимоги з сайту курсу, "
        "прочитає папку `labN/` у репозиторії і за допомогою Gemini складе чек-лист: "
        "чого не вистачає у структурі файлів, які пункти завдання виконані, чи є помилки у виводах."
    )

    with gr.Row():
        with gr.Column(scale=1):
            lab_in = gr.Dropdown(label="Лабораторна", choices=[], interactive=True)
            sources_status = gr.Markdown("_Завантажую список лаб..._")
            run_btn = gr.Button("Перевірити", variant="primary")
            file_out = gr.File(label="Завантажити звіт (.md)")

            with gr.Accordion("Джерела", open=False):
                course_in = gr.Textbox(label="Сайт курсу", value=COURSE_SITE)
                repo_in = gr.Textbox(label="GitHub-репозиторій (owner/name)", value=DEFAULT_REPO)
                branch_in = gr.Textbox(label="Гілка", value="main")
                refresh_btn = gr.Button("Оновити список лаб")
            with gr.Accordion("Налаштування моделі", open=False):
                model_in = gr.Textbox(label="Модель Gemini", value=DEFAULT_MODEL)
                key_in = gr.Textbox(
                    label="API-ключ Gemini (необов'язково, якщо ключ збережено через run.bat або в GEMINI_API_KEY)",
                    type="password",
                )
        with gr.Column(scale=2):
            report_out = gr.Markdown("_Тут з'явиться звіт перевірки._")

    gr.Markdown("### Історія запусків")
    history_out = gr.Dataframe(headers=HISTORY_COLUMNS, value=load_history(), interactive=False, wrap=True)

    # список лаб — при відкритті сторінки і по кнопці "Оновити"
    demo.load(lab_choices, inputs=[course_in, repo_in], outputs=[lab_in, sources_status])
    refresh_btn.click(lab_choices, inputs=[course_in, repo_in], outputs=[lab_in, sources_status])

    run_btn.click(
        check,
        inputs=[course_in, repo_in, lab_in, branch_in, model_in, key_in],
        outputs=[report_out, file_out, history_out],
    )


if __name__ == "__main__":
    demo.launch(inbrowser=True)
