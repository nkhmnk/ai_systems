#!/usr/bin/env python3
"""
Lab Compliance Checker — AI-помічник, який звіряє вимоги здачі лабораторної
роботи (текст із сторінки курсу) з реальним вмістом публічного GitHub-
репозиторію студента і видає чек-лист: що зроблено, що пропущено, де
структура файлів не відповідає вимогам.

Запуск з консолі:
    python checker.py --lab 3 --repo nkhmnk/ai_systems
Запуск з інтерфейсом:
    python app.py

Кожен запуск дописується в журнал runs_log.csv (дата, лаба, тривалість,
токени, кількість пунктів зроблено/частково/не знайдено).
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

try:
    from google import genai
    from google.genai import errors as genai_errors
except ImportError:
    print("Потрібна бібліотека google-genai. Встанови: pip install google-genai", file=sys.stderr)
    raise

# Звідки брати завдання і чий репозиторій перевіряти за замовчуванням
COURSE_SITE = "https://fantkolja.github.io/ai-systems-lectures/"
COURSE_INDEX_URL = COURSE_SITE + "llms.txt"  # машиночитний зміст курсу (див. сторінку /ai/)
DEFAULT_REPO = "nkhmnk/ai_systems"
DEFAULT_MODEL = "gemini-3.8-flash"

# Запасний список на випадок, якщо індекс курсу недоступний
FALLBACK_TASK_FILES = {
    1: "linear_models_task.md",
    2: "nn_task.md",
    3: "transformers_task.md",
    4: "local_models_task.md",
    5: "ft_task.md",
    6: "rag_task.md",
}
TASK_FILENAMES = FALLBACK_TASK_FILES  # для сумісності

# Рядок індексу виду: - [Лабораторна робота 3. Трансформери та LLM](labs/lab3/transformers_task.md): дедлайн 31.10.2026
LAB_LINE_RE = re.compile(
    r"\[(?P<title>[^\]]+)\]\((?P<path>labs/lab(?P<n>\d+)/[^)\s]+\.md)\)"
    r"(?:\s*:\s*дедлайн\s*(?P<deadline>\d{2}\.\d{2}\.\d{4}))?"
)

MAX_NOTEBOOK_CHARS = 60_000  # ліміт тексту з одного ноутбука, щоб не роздувати промпт

HERE = Path(__file__).resolve().parent
LOG_PATH = HERE / "runs_log.csv"
REPORTS_DIR = HERE / "reports"


def discover_labs(course_site: str = COURSE_SITE) -> dict[int, dict]:
    """Читає індекс llms.txt курсу і повертає {номер: {title, url, deadline}}.
    Якщо індекс недоступний — повертає запасний список без назв/дедлайнів."""
    site = course_site.rstrip("/") + "/"
    try:
        r = requests.get(site + "llms.txt", timeout=20)
        r.raise_for_status()
        labs = {}
        for m in LAB_LINE_RE.finditer(r.text):
            n = int(m["n"])
            labs[n] = {"title": m["title"], "url": site + m["path"], "deadline": m["deadline"]}
        if labs:
            return dict(sorted(labs.items()))
    except requests.RequestException:
        pass
    return {n: {"title": f"Лабораторна робота {n}", "url": f"{site}labs/lab{n}/{f}", "deadline": None}
            for n, f in FALLBACK_TASK_FILES.items()}


def repo_lab_folders(repo: str, branch: str = "main") -> set[int]:
    """Номери лаб, для яких у корені репозиторію є папка labN."""
    r = requests.get(f"https://api.github.com/repos/{repo}/contents/?ref={branch}", timeout=20,
                     headers={"Accept": "application/vnd.github+json"})
    if r.status_code != 200:
        return set()
    found = set()
    for item in r.json():
        m = re.fullmatch(r"lab(\d+)", item["name"])
        if item["type"] == "dir" and m:
            found.add(int(m[1]))
    return found


def fetch_task_markdown(lab: int, task_url: str | None = None) -> str:
    url = task_url or discover_labs()[lab]["url"]
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    return r.text


def list_repo_files(repo: str, path: str, branch: str = "main") -> list[dict]:
    """Рекурсивно повертає список файлів (шлях, розмір) у вказаній папці репозиторію."""
    api_url = f"https://api.github.com/repos/{repo}/contents/{path}?ref={branch}"
    r = requests.get(api_url, timeout=30, headers={"Accept": "application/vnd.github+json"})
    if r.status_code == 404:
        return []
    r.raise_for_status()
    files = []
    for item in r.json():
        if item["type"] == "dir":
            files.extend(list_repo_files(repo, item["path"], branch))
        else:
            files.append({"path": item["path"], "size": item["size"], "download_url": item["download_url"]})
    return files


def extract_notebook_text(raw_url: str) -> str:
    """Витягує лише текст клітинок (код + markdown) з .ipynb, без важких виводів/картинок."""
    r = requests.get(raw_url, timeout=60)
    r.raise_for_status()
    try:
        nb = r.json()
    except json.JSONDecodeError:
        return ""
    parts = []
    for i, cell in enumerate(nb.get("cells", [])):
        src = "".join(cell.get("source", []))
        parts.append(f"### CELL {i} [{cell.get('cell_type', '?')}]\n{src}")
        for out in cell.get("outputs", []):
            if "text" in out:
                parts.append(f"OUTPUT: {''.join(out['text'])[:500]}")
            if out.get("ename"):
                parts.append(f"ERROR: {out['ename']}: {out.get('evalue', '')}")
    text = "\n\n".join(parts)
    if len(text) > MAX_NOTEBOOK_CHARS:
        half = MAX_NOTEBOOK_CHARS // 2
        text = text[:half] + "\n\n...[скорочено]...\n\n" + text[-half:]
    return text


def build_submission_summary(repo: str, lab: int, branch: str = "main", log=print,
                             files: list[dict] | None = None) -> str:
    if files is None:
        files = list_repo_files(repo, f"lab{lab}", branch)
    if not files:
        return f"УВАГА: у репозиторії не знайдено жодного файлу в папці lab{lab}/."

    lines = [f"Файли в lab{lab}/ (всього {len(files)}):"]
    lines += [f"- {f['path']}  ({f['size']} байт)" for f in files]

    notebook_sections = []
    for f in files:
        if f["path"].endswith(".ipynb"):
            log(f"  -> витягую текст з {f['path']} ...")
            notebook_sections.append(f"\n=== Вміст {f['path']} ===\n{extract_notebook_text(f['download_url'])}")

    return "\n".join(lines) + "\n" + "\n".join(notebook_sections)


PROMPT_TEMPLATE = """\
Ти — асистент, що перевіряє здачу лабораторної роботи студента з курсу
"Системи штучного інтелекту". Нижче йде (1) повний текст завдання лабораторної
роботи з сайту курсу, включно з розділом вимог до здачі, і (2) опис реального
вмісту репозиторію студента на GitHub (список файлів + витягнутий текст клітинок
ноутбуків).

Твоя задача:
1. Знайти в тексті завдання розділ з вимогами до здачі (здебільшого "Як здавати
   лабу" або подібний) і очікувану структуру файлів репозиторію.
2. Порівняти очікувану структуру з реальним списком файлів і вказати точні
   розбіжності (чого не вистачає, що зайве, неправильні шляхи/назви).
3. Пройтись по змістовних пунктах завдання (вправи, розділи, що саме треба
   зробити) і для кожного визначити статус: "done", "partial",
   "missing" — на основі вмісту клітинок ноутбука (код + виводи).
4. Виявити явні помилки виконання (трейсбеки/ERROR у виводах клітинок).

Поверни ЛИШЕ валідний JSON (без markdown-огорожі) за такою схемою:
{{
  "structure_check": {{
    "expected": ["список очікуваних шляхів файлів з вимог"],
    "found": ["список реальних шляхів файлів"],
    "missing": ["очікувані, яких нема"],
    "unexpected_but_ok": ["реальні файли, яких нема у вимогах, але це не проблема"]
  }},
  "checklist": [
    {{"item": "короткий опис пункту завдання", "status": "done|partial|missing",
      "comment": "коротке пояснення, на основі чого зроблений висновок"}}
  ],
  "errors_found": ["список явних помилок виконання (traceback), якщо є"],
  "overall_summary": "2-4 речення підсумку українською: чи лабу можна зараховувати, що терміново поправити"
}}

=== ЗАВДАННЯ ЛАБОРАТОРНОЇ РОБОТИ (з сайту курсу) ===
{task_md}

=== ВМІСТ РЕПОЗИТОРІЮ СТУДЕНТА ===
{submission_summary}
"""


KEY_FILE = HERE / ".gemini_key"  # локальний файл з ключем (у .gitignore, на GitHub не потрапляє)


def get_saved_api_key() -> str | None:
    """Ключ зі змінної GEMINI_API_KEY або з файлу .gemini_key поруч зі скриптом."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key and KEY_FILE.exists():
        key = KEY_FILE.read_text(encoding="utf-8-sig").strip()
    return key or None


RETRY_DELAYS_SEC = (5, 15)  # паузи між повторами, якщо модель перевантажена
REQUEST_TIMEOUT_SEC = 90     # максимум очікування відповіді на один запит


def _is_timeout(e: Exception) -> bool:
    """Тайм-аут мережевого запиту (httpx/httpcore/стандартний) — вважаємо, що модель перевантажена."""
    return isinstance(e, TimeoutError) or "timeout" in type(e).__name__.lower()
MAX_FALLBACK_MODELS = 3
_SKIP_MODEL_WORDS = ("image", "tts", "audio", "live", "embedding", "vision", "thinking-exp")


def _fallback_models(client, current: str) -> list[str]:
    """Інші доступні flash-моделі, що вміють generateContent (на випадок перевантаження основної)."""
    names = []
    try:
        for m in client.models.list():
            name = (m.name or "").removeprefix("models/")
            actions = getattr(m, "supported_actions", None) or []
            if ("flash" in name and name != current and "generateContent" in actions
                    and not any(w in name for w in _SKIP_MODEL_WORDS)):
                names.append(name)
    except Exception:
        return []
    return sorted(set(names), reverse=True)[:MAX_FALLBACK_MODELS]


def _generate(client, model: str, prompt: str):
    return client.models.generate_content(
        model=model,
        contents=prompt,
        config={"response_mime_type": "application/json"},
    )


def call_gemini(prompt: str, model: str = DEFAULT_MODEL, api_key: str | None = None,
                log=print) -> tuple[dict, dict]:
    """Повертає (розібраний JSON-результат, статистику: токени + реально використана модель).

    Якщо модель перевантажена (5xx / 429) — повторює запит з паузами; якщо так і не
    відповіла або недоступна (404) — пробує інші безкоштовні flash-моделі."""
    api_key = api_key or get_saved_api_key()
    if not api_key:
        raise RuntimeError("Не знайдено API-ключ: встав його в інтерфейсі, у файл .gemini_key "
                           "або в змінну середовища GEMINI_API_KEY.")
    # таймаут на один запит: без нього при перевантаженні Google запит може висіти безкінечно
    client = genai.Client(api_key=api_key, http_options={"timeout": REQUEST_TIMEOUT_SEC * 1000})

    candidates, tried, last_err, retries = [model], set(), None, 0
    while candidates:
        m = candidates.pop(0)
        if m in tried:
            continue
        tried.add(m)
        for attempt in range(len(RETRY_DELAYS_SEC) + 1):
            try:
                resp = _generate(client, m, prompt)
                usage = getattr(resp, "usage_metadata", None)
                stats = {
                    "prompt_tokens": getattr(usage, "prompt_token_count", None) or 0,
                    "output_tokens": getattr(usage, "candidates_token_count", None) or 0,
                    "model_used": m,
                    "retries": retries,
                }
                return json.loads(resp.text), stats
            except Exception as e:
                if not isinstance(e, genai_errors.APIError) and not _is_timeout(e):
                    raise
                last_err = e
                code = getattr(e, "code", None) if isinstance(e, genai_errors.APIError) else "timeout"
                busy = code in (429, 500, 502, 503, 504, "timeout")
                if busy and attempt < len(RETRY_DELAYS_SEC):
                    delay = RETRY_DELAYS_SEC[attempt]
                    retries += 1
                    log(f"    {m} перевантажена ({code}), повтор через {delay} с...")
                    time.sleep(delay)
                    continue
                if busy or code == 404:  # переходимо на іншу модель
                    if not any(c not in tried for c in candidates):
                        candidates += _fallback_models(client, m)
                    nxt = next((c for c in candidates if c not in tried), None)
                    if nxt:
                        log(f"    {m} недоступна ({code}), пробую {nxt}...")
                    break
                raise  # інші помилки (напр. невірний ключ 400/403) — одразу показуємо
    raise RuntimeError(f"Жодна модель Gemini зараз не відповідає. Остання помилка: {last_err}")


def render_report_md(lab: int, repo: str, result: dict, stats: dict | None = None) -> str:
    sc = result.get("structure_check", {})
    lines = [f"# Звіт перевірки — lab{lab} ({repo})", ""]
    lines.append(f"_Згенеровано автоматично: {time.strftime('%Y-%m-%d %H:%M:%S')}_")
    if stats:
        lines.append(
            f"_Модель: {stats['model']} · час: {stats['duration_sec']} с · "
            f"токени: {stats['prompt_tokens']} вхід / {stats['output_tokens']} вихід_"
        )
        if stats.get("task_url"):
            dl = f" · дедлайн: **{stats['deadline']}**" if stats.get("deadline") else ""
            lines.append(f"_Завдання: {stats['task_url']}{dl}_")
    lines.append("")

    lines.append("## Структура файлів")
    missing = sc.get("missing", [])
    if missing:
        lines.append("**Відсутні файли/папки (за вимогами):**")
        lines += [f"- ❌ {m}" for m in missing]
    else:
        lines.append("✅ Усі очікувані файли на місці.")
    lines.append("")

    lines.append("## Чек-лист виконання завдання")
    lines.append("| Статус | Пункт | Коментар |")
    lines.append("|---|---|---|")
    icon = {"done": "✅", "partial": "⚠️", "missing": "❌"}
    for item in result.get("checklist", []):
        st = item.get("status", "?")
        lines.append(f"| {icon.get(st, st)} | {item.get('item', '')} | {item.get('comment', '')} |")
    lines.append("")

    errors = result.get("errors_found", [])
    if errors:
        lines.append("## Знайдені помилки виконання")
        lines += [f"- {e}" for e in errors]
        lines.append("")

    lines.append("## Підсумок")
    lines.append(result.get("overall_summary", ""))
    return "\n".join(lines)


def append_log(row: dict) -> None:
    new_file = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def run_check(lab: int, repo: str = DEFAULT_REPO, branch: str = "main", model: str = DEFAULT_MODEL,
              api_key: str | None = None, task_url: str | None = None,
              course_site: str = COURSE_SITE, log=print) -> tuple[str, Path | None]:
    """Повний цикл перевірки. Повертає (текст звіту markdown, шлях до збереженого файлу).
    Якщо папки labN у репозиторії ще немає — одразу повертає пояснення, без запиту до Gemini."""
    t_start = time.time()

    log(f"[1/4] Завантажую текст завдання для lab{lab}...")
    deadline = None
    if not task_url:
        labs = discover_labs(course_site)
        if lab not in labs:
            raise ValueError(f"У змісті курсу немає лабораторної №{lab}. Доступні: {sorted(labs)}")
        task_url, deadline = labs[lab]["url"], labs[lab]["deadline"]
    task_md = fetch_task_markdown(lab, task_url)

    log(f"[2/4] Читаю вміст репозиторію {repo}/lab{lab}...")
    files = list_repo_files(repo, f"lab{lab}", branch)
    if not files:
        # Лаби ще немає в репозиторії — нема що перевіряти, Gemini не викликаємо
        dl = f" (дедлайн {deadline})" if deadline else ""
        report = (
            f"# Перевірка — lab{lab} ({repo})\n\n"
            f"⛔ **У репозиторії ще немає папки `lab{lab}/`** — перевіряти нічого.\n\n"
            f"Спочатку зроби лабу{dl} і запуш її на GitHub у папку `lab{lab}/`, "
            f"а потім запусти перевірку ще раз.\n\n"
            f"Завдання: {task_url}"
        )
        log("Лаби ще немає в репозиторії — перевірку пропущено.")
        return report, None
    submission_summary = build_submission_summary(repo, lab, branch, log=log, files=files)

    log(f"[3/4] Надсилаю запит до {model}...")
    prompt = PROMPT_TEMPLATE.format(task_md=task_md, submission_summary=submission_summary)
    result, tokens = call_gemini(prompt, model, api_key, log=log)
    model = tokens.pop("model_used", model)

    duration = round(time.time() - t_start, 1)
    stats = {"model": model, "duration_sec": duration, "deadline": deadline, "task_url": task_url, **tokens}

    log("[4/4] Готую звіт...")
    report = render_report_md(lab, repo, result, stats)

    REPORTS_DIR.mkdir(exist_ok=True)
    out_path = REPORTS_DIR / f"report_lab{lab}_{time.strftime('%Y%m%d_%H%M%S')}.md"
    out_path.write_text(report, encoding="utf-8")

    statuses = [i.get("status") for i in result.get("checklist", [])]
    append_log({
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "lab": lab,
        "repo": repo,
        "model": model,
        "duration_sec": duration,
        "prompt_tokens": tokens["prompt_tokens"],
        "output_tokens": tokens["output_tokens"],
        "retries": tokens.get("retries", 0),
        "done": statuses.count("done"),
        "partial": statuses.count("partial"),
        "missing": statuses.count("missing"),
        "missing_files": len(result.get("structure_check", {}).get("missing", [])),
        "errors_found": len(result.get("errors_found", [])),
        "report_file": out_path.name,
    })
    return report, out_path


def main():
    parser = argparse.ArgumentParser(description="Перевірка відповідності лабораторної вимогам курсу")
    parser.add_argument("--lab", type=int, required=True, help="номер лаби")
    parser.add_argument("--repo", type=str, default=DEFAULT_REPO, help=f"за замовчуванням {DEFAULT_REPO}")
    parser.add_argument("--branch", type=str, default="main")
    parser.add_argument("--course", type=str, default=COURSE_SITE, help="адреса сайту курсу")
    parser.add_argument("--task-url", type=str, default=None, help="перевизначити URL завдання вручну")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="модель Gemini")
    args = parser.parse_args()

    report, out_path = run_check(args.lab, args.repo, args.branch, args.model,
                                 task_url=args.task_url, course_site=args.course)
    if out_path:
        print(f"\nГотово! Звіт збережено: {out_path}\n")
    print(report)


if __name__ == "__main__":
    main()
