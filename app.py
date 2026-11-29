"""NormaCheck — ИИ-ассистент проверки проектных решений по строительным нормам РК.
Команда Algoritmica, группа РПЗС-25-2. Прототип КТ 3.

Запуск локально:  streamlit run app.py
"""
from __future__ import annotations

import os
from datetime import datetime

import streamlit as st

from core import (
    FOLLOWUP_PROMPT, OBJECT_TYPES, SYSTEM_PROMPT, Retriever, build_followup, build_prompt, load_kb,
)
from llm import LLMError, generate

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
st.title("Проверка проектного решения по строительным нормам РК")
st.write("Опишите проектное решение с размерами — ассистент найдёт подходящие пункты СП РК и СН РК, "
         "сравнит с ними проект и покажет нарушения со ссылками на пункты и советами, как исправить.")

st.markdown("**1. Что проверяем**")
st.selectbox("Тип проверки", list(OBJECT_TYPES), key="otype", label_visibility="collapsed")

st.markdown("**Примеры** (нажмите, чтобы подставить):")
cols = st.columns(len(EXAMPLES))
for col, key in zip(cols, EXAMPLES):
    col.button(key, on_click=use_example, args=(key,))

st.markdown("**2. Описание проекта**")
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
        violations = sum(1 for line in report.splitlines() if line.lstrip().startswith("|") and "❌" in line)
        ss.result = dict(desc=ss.desc, otype=ss.otype, params=params, clauses=clauses,
                         prompt=prompt, report=report, model=model_used,
                         time=datetime.now().strftime("%d.%m.%Y %H:%M"))
        ss.history.append({"time": ss.result["time"], "otype": ss.otype, "violations": violations})

res = ss.result
if res:
    left, right = st.columns([3, 2])
    with left:
        st.markdown("### 3. Отчёт ИИ")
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

    st.markdown("### 4. Уточняющие вопросы")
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
            st.markdown(ans)
        ss.chat.append({"role": "assistant", "content": ans})
