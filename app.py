"""NormaCheck — ИИ-ассистент проверки проектных решений по строительным нормам РК.
Команда Algoritmica, группа РПЗС-25-2. Прототип КТ 3.

Запуск локально:  streamlit run app.py
"""
from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone

import streamlit as st

from core import (
    FOLLOWUP_PROMPT, OBJECT_TYPES, SYSTEM_PROMPT, Retriever, build_followup, build_prompt, load_kb,
)
from llm import LLMError, generate

KZ_TZ = timezone(timedelta(hours=5))  # время Казахстана (UTC+5); сервер Streamlit работает по UTC

st.set_page_config(page_title="NormaCheck — проверка по нормам РК", page_icon="📐", layout="wide")

EXAMPLES = {
    "Лестница 5-этажного дома": (
        "Лестницы и эвакуация",
        "5-этажный жилой дом секционного типа, III класс. Ширина лестничного марша 0,9 м, уклон марша 1:1,75, "
        "высота этажа 3 м. Одна лестничная клетка типа Л1. Ширина входной двери в подъезд 0,8 м.",
    ),
    "Квартира": (
        "Квартира: комнаты, кухня, высота",
        "Двухкомнатная квартира в жилом доме IV класса. Высота потолка 2,45 м. Площадь кухни 7 м2, "
        "площадь спальни 9,5 м2, ширина спальни 2,6 м, ширина гостиной 3,2 м, высота коридора 2,2 м.",
    ),
    "Пандус у входа": (
        "Вход, пандус, доступность (МГН)",
        "Вход в жилой дом с пандусом. Уклон пандуса 1:12, высота подъёма 0,9 м, ширина пандуса 1,0 м, "
        "площадка перед входом 1,8 х 1,8 м, ширина входной двери 0,9 м, порог 2 см.",
    ),
    "9-этажный дом без лифта": (
        "Жилой многоквартирный дом (общая проверка)",
        "9-этажный жилой дом III класса, отметка пола верхнего этажа 24 м. Лифт не предусмотрен. "
        "Общая площадь квартир на этаже 520 м2, одна лестничная клетка. Ширина общего коридора 1,1 м.",
    ),
}


def clean(text: str) -> str:
    """Убирает HTML-переносы <br>, которые ИИ иногда ставит в таблицу: Streamlit показывает их как текст."""
    return re.sub(r"\s*[;,]?\s*<br\s*/?>\s*", "; ", text, flags=re.IGNORECASE)


def secret(name: str, default: str = "") -> str:
    try:
        return st.secrets.get(name, os.getenv(name, default))
    except Exception:
        return os.getenv(name, default)


@st.cache_resource
def get_kb():
    clauses, docs = load_kb()
    return Retriever(clauses), clauses, docs


retriever, all_clauses, docs = get_kb()

# ---------- Оформление (только внешний вид, функции не меняются) ----------
CSS = """
<style>
:root { --nc-navy:#14213D; --nc-navy2:#1E3A6E; --nc-orange:#D9662B; --nc-orange2:#E8894F;
        --nc-paper:#F6F5F0; --nc-line:#E3DFD3; --nc-soft:#4A5568; }
[data-testid="stAppViewContainer"] { background: var(--nc-paper); }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1200px; }

/* Шапка */
.nc-hero { background: linear-gradient(120deg, var(--nc-navy) 0%, var(--nc-navy2) 70%, #2B4C8C 100%);
  border-radius: 20px; padding: 34px 38px 30px; margin-bottom: 26px; position: relative; overflow: hidden;
  box-shadow: 0 10px 30px rgba(20,33,61,.18); }
.nc-hero:after { content:""; position:absolute; right:-60px; top:-60px; width:260px; height:260px;
  border-radius:50%; background: radial-gradient(circle, rgba(217,102,43,.45), rgba(217,102,43,0) 70%); z-index: 0; }
.nc-hero > * { position: relative; z-index: 1; }
.nc-eyebrow { color: var(--nc-orange2); font-weight: 700; letter-spacing: 2px; font-size: 13px;
  text-transform: uppercase; margin-bottom: 8px; }
.nc-hero h1 { color: #FFFFFF !important; font-size: 38px !important; line-height: 1.15 !important;
  margin: 0 0 12px 0 !important; padding: 0 !important; font-weight: 800 !important; }
.nc-hero p { color: #D5DEEE !important; font-size: 17px; margin: 0 0 18px 0; max-width: 820px; }
.nc-chips { display: flex; flex-wrap: wrap; gap: 10px; position: relative; z-index: 1; }
.nc-chip { background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.25); color: #FFFFFF;
  padding: 6px 14px; border-radius: 999px; font-size: 14px; font-weight: 600; }

/* Заголовки шагов */
.nc-step { display: flex; align-items: center; gap: 12px; font-size: 20px; font-weight: 800;
  color: var(--nc-navy); margin: 18px 0 10px; }
.nc-step span { background: linear-gradient(135deg, var(--nc-orange), var(--nc-orange2)); color: #fff;
  width: 32px; height: 32px; border-radius: 50%; display: inline-flex; align-items: center;
  justify-content: center; font-size: 16px; box-shadow: 0 4px 10px rgba(217,102,43,.35); }
h3 { color: var(--nc-navy) !important; }

/* Кнопки примеров и скачивания */
.stButton > button, [data-testid="stDownloadButton"] > button {
  border-radius: 999px; border: 1.5px solid var(--nc-orange); color: var(--nc-orange);
  background: #FFFFFF; font-weight: 600; transition: all .15s ease; }
.stButton > button:hover, [data-testid="stDownloadButton"] > button:hover {
  background: var(--nc-orange); color: #FFFFFF; border-color: var(--nc-orange); }
/* Главная кнопка «Проверить» */
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(90deg, var(--nc-orange), var(--nc-orange2)); color: #FFFFFF; border: none;
  padding: 0.6rem 2.2rem; font-size: 17px; font-weight: 700; box-shadow: 0 6px 16px rgba(217,102,43,.35); }
.stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
  filter: brightness(1.05); color: #FFFFFF; }

/* Поле описания и выбор типа */
.stTextArea textarea { background: #FFFFFF; border-radius: 12px; }
[data-baseweb="select"] > div { background: #FFFFFF; border-radius: 12px; }

/* Таблицы отчёта и параметров */
[data-testid="stMarkdownContainer"] table, [data-testid="stTable"] table {
  border-collapse: collapse; width: 100%; background: #FFFFFF; border-radius: 12px; overflow: hidden;
  box-shadow: 0 2px 10px rgba(20,33,61,.07); }
[data-testid="stMarkdownContainer"] th, [data-testid="stTable"] th {
  background: var(--nc-navy) !important; color: #FFFFFF !important; font-weight: 700; }
[data-testid="stMarkdownContainer"] th, [data-testid="stMarkdownContainer"] td,
[data-testid="stTable"] th, [data-testid="stTable"] td { padding: 8px 12px; text-align: left; }
[data-testid="stMarkdownContainer"] td, [data-testid="stTable"] td { border-bottom: 1px solid var(--nc-line); }
[data-testid="stMarkdownContainer"] tr:nth-child(even) td { background: #FAF9F5; }

/* Найденные пункты норм */
[data-testid="stExpander"] { background: #FFFFFF; border-radius: 12px; border-left: 4px solid var(--nc-orange); }

/* Боковая панель */
[data-testid="stSidebar"] { background: linear-gradient(180deg, var(--nc-navy) 0%, var(--nc-navy2) 100%); }
[data-testid="stSidebar"] * { color: #E3E9F5 !important; }
[data-testid="stSidebar"] a { color: #F4A97C !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.2); }

/* Телефон */
@media (max-width: 640px) {
  .nc-hero { padding: 24px 20px; border-radius: 16px; }
  .nc-hero h1 { font-size: 26px !important; }
  .nc-hero p { font-size: 15px; }
  .block-container { padding-top: 1rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def step(num: str, text: str):
    st.markdown(f'<div class="nc-step"><span>{num}</span>{text}</div>', unsafe_allow_html=True)


ss = st.session_state
ss.setdefault("desc", "")
ss.setdefault("otype", list(OBJECT_TYPES)[0])
ss.setdefault("result", None)
ss.setdefault("chat", [])
ss.setdefault("history", [])


def use_example(key: str):
    otype, text = EXAMPLES[key]
    ss.otype, ss.desc = otype, text


# ---------- Боковая панель ----------
with st.sidebar:
    st.markdown("## 📐 NormaCheck")
    st.caption("ИИ-ассистент проверки проектных решений по нормам РК · команда Algoritmica")
    st.markdown("**База знаний**")
    for code, d in docs.items():
        n = sum(1 for c in all_clauses if c.doc == code)
        st.markdown(f"- [{code}]({d['url']}) «{d['title']}» — {n} п.")
    st.caption(f"Всего пунктов: {len(all_clauses)}. Источник: официальный фонд ЕГФНТД.")
    if ss.history:
        st.markdown("**История проверок**")
        for i, h in enumerate(reversed(ss.history[-5:])):
            st.caption(f"{h['time']} · {h['otype']} · нарушений: {h['violations']}")
    st.divider()
    st.caption("Ассистент не заменяет экспертизу. Итоговое решение принимает специалист.")

# ---------- Шаг 1–2: ввод ----------
st.markdown(
    f"""<div class="nc-hero">
<div class="nc-eyebrow">📐 NormaCheck · команда Algoritmica</div>
<h1>Проверка проектного решения по строительным нормам РК</h1>
<p>Опишите проектное решение с размерами — ассистент найдёт подходящие пункты СП РК и СН РК, сравнит с ними проект и покажет нарушения со ссылками на пункты и советами, как исправить.</p>
<div class="nc-chips"><span class="nc-chip">{len(all_clauses)} пункта норм</span><span class="nc-chip">{len(docs)} документа РК</span><span class="nc-chip">ИИ: Google Gemini</span></div>
</div>""",
    unsafe_allow_html=True,
)

step("1", "Что проверяем")
st.selectbox("Тип проверки", list(OBJECT_TYPES), key="otype", label_visibility="collapsed")

st.markdown("**Примеры** (нажмите, чтобы подставить):")
cols = st.columns(len(EXAMPLES))
for col, key in zip(cols, EXAMPLES):
    col.button(key, on_click=use_example, args=(key,))

step("2", "Описание проекта")
st.text_area(
    "Описание", key="desc", height=140, label_visibility="collapsed",
    placeholder="Например: 5-этажный жилой дом, ширина лестничного марша 0,9 м, высота этажа 3 м",
)
st.caption("Загрузка PDF проекта — на следующем этапе (КТ 4). Сейчас — текстовое описание.")

check = st.button("🔍 Проверить", type="primary")
if check and not ss.desc.strip():
    st.warning("Сначала опишите проектное решение или выберите пример.")
    check = False

# ---------- Шаг 3–4: поиск + ИИ ----------
if check:
    ss.chat = []
    with st.status("Идёт проверка…", expanded=True) as status:
        st.write("Ищу подходящие пункты СН РК и СП РК в базе знаний…")
        found, params, topics = retriever.retrieve(ss.desc, ss.otype)
        clauses = [c for c, _ in found]
        st.write(f"Найдено пунктов: {len(clauses)}. Передаю их ИИ вместе с описанием…")
        prompt = build_prompt(ss.desc, ss.otype, clauses, params)
        try:
            report, model_used = generate(prompt, SYSTEM_PROMPT, secret("GEMINI_API_KEY"), secret("GEMINI_MODEL") or None)
            status.update(label="Проверка завершена", state="complete", expanded=False)
        except LLMError as e:
            status.update(label="Ошибка ИИ", state="error")
            st.error(str(e))
            report, model_used = None, None
    if report:
        report = clean(report)
        violations = sum(1 for line in report.splitlines() if line.lstrip().startswith("|") and "❌" in line)
        ss.result = dict(desc=ss.desc, otype=ss.otype, params=params, clauses=clauses,
                         prompt=prompt, report=report, model=model_used,
                         time=datetime.now(KZ_TZ).strftime("%d.%m.%Y %H:%M"))
        ss.history.append({"time": ss.result["time"], "otype": ss.otype, "violations": violations})

res = ss.result
if res:
    left, right = st.columns([3, 2])
    with left:
        step("3", "Отчёт ИИ")
        with st.container(border=True):
            st.markdown(res["report"])
            st.caption(f"Модель: {res['model']} · {res['time']}")
    with right:
        st.markdown("### Распознанные параметры")
        if res["params"]:
            st.table([{"Параметр": p["name"], "Значение": f"{p['value']} {p['unit']}".strip()} for p in res["params"]])
        else:
            st.info("Числовых параметров не распознано — ИИ работает по тексту описания.")
        st.markdown(f"### Найденные пункты норм ({len(res['clauses'])})")
        for c in res["clauses"]:
            with st.expander(f"[{c.id}] {c.ref()}"):
                st.write(c.text)
                st.markdown(f"[Открыть документ]({c.url}) · «{c.doc_title}»")

    # ---------- Шаг 5: сохранение и уточнения ----------
    md = (
        f"# Отчёт NormaCheck\n\nДата: {res['time']}\n\nТип проверки: {res['otype']}\n\n"
        f"## Описание проекта\n{res['desc']}\n\n## Отчёт\n{res['report']}\n\n## Использованные пункты норм\n"
        + "\n".join(f"- [{c.id}] {c.ref()} — {c.text} ({c.url})" for c in res["clauses"])
        + "\n\n---\nОтчёт подготовлен ИИ (Google Gemini) и требует проверки специалистом.\n"
    )
    st.download_button("💾 Скачать отчёт (.md)", md, file_name="normacheck_report.md", mime="text/markdown")

    step("4", "Уточняющие вопросы")
    for m in ss.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    q = st.chat_input("Например: почему ширина марша 0,9 м — это нарушение?")
    if q:
        ss.chat.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            try:
                ans, _ = generate(build_followup(q, res["prompt"], res["report"], ss.chat[:-1]),
                                  FOLLOWUP_PROMPT, secret("GEMINI_API_KEY"), secret("GEMINI_MODEL") or None)
            except LLMError as e:
                ans = f"Ошибка ИИ: {e}"
            ans = clean(ans)
            st.markdown(ans)
        ss.chat.append({"role": "assistant", "content": ans})
