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

# Внутренние ключи примеров (по-русски, как в базе знаний). Названия кнопок и тексты — в LANG ниже.
EXAMPLE_KEYS = ["stairs", "flat", "ramp", "nolift"]
EXAMPLE_TYPES = {
    "stairs": "Лестницы и эвакуация",
    "flat": "Квартира: комнаты, кухня, высота",
    "ramp": "Вход, пандус, доступность (МГН)",
    "nolift": "Жилой многоквартирный дом (общая проверка)",
}

# ---------- Тексты интерфейса на трёх языках ----------
LANG = {
    "ru": {
        "label": "Рус",
        "ai_lang": None,  # русский — язык по умолчанию в промпте, ничего не добавляем
        "eyebrow": "📐 NormaCheck · команда Algoritmica",
        "title": "Проверка проектного решения по строительным нормам РК",
        "intro": "Опишите проектное решение с размерами — ассистент найдёт подходящие пункты СП РК и СН РК, "
                 "сравнит с ними проект и покажет нарушения со ссылками на пункты и советами, как исправить.",
        "chip_clauses": "{n} пункта норм", "chip_docs": "{n} документа РК", "chip_ai": "ИИ: Google Gemini",
        "step1": "Что проверяем", "step2": "Описание проекта", "step3": "Отчёт ИИ", "step4": "Уточняющие вопросы",
        "examples": "**Примеры** (нажмите, чтобы подставить):",
        "placeholder": "Например: 5-этажный жилой дом, ширина лестничного марша 0,9 м, высота этажа 3 м",
        "pdf_note": "Загрузка PDF проекта — на следующем этапе (КТ 4). Сейчас — текстовое описание.",
        "check": "🔍 Проверить",
        "empty": "Сначала опишите проектное решение или выберите пример.",
        "running": "Идёт проверка…",
        "searching": "Ищу подходящие пункты СН РК и СП РК в базе знаний…",
        "found": "Найдено пунктов: {n}. Передаю их ИИ вместе с описанием…",
        "done": "Проверка завершена", "error": "Ошибка ИИ", "model": "Модель",
        "params": "Распознанные параметры", "param_col": "Параметр", "value_col": "Значение",
        "no_params": "Числовых параметров не распознано — ИИ работает по тексту описания.",
        "clauses": "Найденные пункты норм ({n})", "open_doc": "Открыть документ",
        "download": "💾 Скачать отчёт (.md)",
        "chat": "Например: почему ширина марша 0,9 м — это нарушение?",
        "sb_caption": "ИИ-ассистент проверки проектных решений по нормам РК · команда Algoritmica",
        "sb_kb": "**База знаний**", "sb_points": "п.",
        "sb_total": "Всего пунктов: {n}. Источник: официальный фонд ЕГФНТД.",
        "sb_history": "**История проверок**", "sb_viol": "нарушений",
        "sb_disclaimer": "Ассистент не заменяет экспертизу. Итоговое решение принимает специалист.",
        "md_title": "Отчёт NormaCheck", "md_date": "Дата", "md_type": "Тип проверки",
        "md_desc": "Описание проекта", "md_report": "Отчёт", "md_clauses": "Использованные пункты норм",
        "md_footer": "Отчёт подготовлен ИИ (Google Gemini) и требует проверки специалистом.",
        "types": {k: k for k in OBJECT_TYPES},
        "ex_names": {"stairs": "Лестница 5-этажного дома", "flat": "Квартира",
                     "ramp": "Пандус у входа", "nolift": "9-этажный дом без лифта"},
        "ex_texts": {
            "stairs": "5-этажный жилой дом секционного типа, III класс. Ширина лестничного марша 0,9 м, уклон марша 1:1,75, "
                      "высота этажа 3 м. Одна лестничная клетка типа Л1. Ширина входной двери в подъезд 0,8 м.",
            "flat": "Двухкомнатная квартира в жилом доме IV класса. Высота потолка 2,45 м. Площадь кухни 7 м2, "
                    "площадь спальни 9,5 м2, ширина спальни 2,6 м, ширина гостиной 3,2 м, высота коридора 2,2 м.",
            "ramp": "Вход в жилой дом с пандусом. Уклон пандуса 1:12, высота подъёма 0,9 м, ширина пандуса 1,0 м, "
                    "площадка перед входом 1,8 х 1,8 м, ширина входной двери 0,9 м, порог 2 см.",
            "nolift": "9-этажный жилой дом III класса, отметка пола верхнего этажа 24 м. Лифт не предусмотрен. "
                      "Общая площадь квартир на этаже 520 м2, одна лестничная клетка. Ширина общего коридора 1,1 м.",
        },
        "param_names": {},
    },
    "kz": {
        "label": "Қаз",
        "ai_lang": "казахском",
        "eyebrow": "📐 NormaCheck · Algoritmica командасы",
        "title": "ҚР құрылыс нормалары бойынша жобалық шешімді тексеру",
        "intro": "Жобалық шешімді өлшемдерімен сипаттаңыз — көмекші ҚР ЕЖ және ҚР ҚН-ның қажетті тармақтарын тауып, "
                 "жобаны солармен салыстырады және бұзушылықтарды тармақтарға сілтемемен және түзету жолдарымен көрсетеді.",
        "chip_clauses": "{n} норма тармағы", "chip_docs": "ҚР {n} құжаты", "chip_ai": "ЖИ: Google Gemini",
        "step1": "Не тексереміз", "step2": "Жоба сипаттамасы", "step3": "ЖИ есебі", "step4": "Нақтылау сұрақтары",
        "examples": "**Мысалдар** (қою үшін басыңыз):",
        "placeholder": "Мысалы: 5 қабатты тұрғын үй, баспалдақ маршының ені 0,9 м, қабат биіктігі 3 м",
        "pdf_note": "Жоба PDF-ін жүктеу — келесі кезеңде (4-БН). Қазір — мәтіндік сипаттама.",
        "check": "🔍 Тексеру",
        "empty": "Алдымен жобалық шешімді сипаттаңыз немесе мысал таңдаңыз.",
        "running": "Тексеру жүріп жатыр…",
        "searching": "Білім базасынан ҚР ҚН және ҚР ЕЖ тармақтарын іздеп жатырмын…",
        "found": "Табылған тармақтар: {n}. Оларды сипаттамамен бірге ЖИ-ге беріп жатырмын…",
        "done": "Тексеру аяқталды", "error": "ЖИ қатесі", "model": "Модель",
        "params": "Танылған параметрлер", "param_col": "Параметр", "value_col": "Мәні",
        "no_params": "Сандық параметрлер танылмады — ЖИ сипаттама мәтіні бойынша жұмыс істейді.",
        "clauses": "Табылған норма тармақтары ({n})", "open_doc": "Құжатты ашу",
        "download": "💾 Есепті жүктеу (.md)",
        "chat": "Мысалы: неге 0,9 м марш ені — бұзушылық?",
        "sb_caption": "ҚР нормалары бойынша жобалық шешімдерді тексеретін ЖИ-көмекші · Algoritmica командасы",
        "sb_kb": "**Білім базасы**", "sb_points": "тарм.",
        "sb_total": "Барлық тармақ: {n}. Дереккөз: НТҚ бірыңғай мемлекеттік қоры (ЕГФНТД).",
        "sb_history": "**Тексеру тарихы**", "sb_viol": "бұзушылық",
        "sb_disclaimer": "Көмекші сараптаманы алмастырмайды. Соңғы шешімді маман қабылдайды.",
        "md_title": "NormaCheck есебі", "md_date": "Күні", "md_type": "Тексеру түрі",
        "md_desc": "Жоба сипаттамасы", "md_report": "Есеп", "md_clauses": "Пайдаланылған норма тармақтары",
        "md_footer": "Есепті ЖИ (Google Gemini) дайындады, оны маман тексеруі керек.",
        "types": {
            "Жилой многоквартирный дом (общая проверка)": "Көппәтерлі тұрғын үй (жалпы тексеру)",
            "Лестницы и эвакуация": "Баспалдақтар және эвакуация",
            "Квартира: комнаты, кухня, высота": "Пәтер: бөлмелер, ас үй, биіктік",
            "Вход, пандус, доступность (МГН)": "Кіреберіс, пандус, мүмкіндігі шектеулі жандарға қолжетімділік",
            "Лифты и лифтовые холлы": "Лифтілер және лифт холлдары",
        },
        "ex_names": {"stairs": "5 қабатты үйдің баспалдағы", "flat": "Пәтер",
                     "ramp": "Кіреберістегі пандус", "nolift": "Лифтісіз 9 қабатты үй"},
        "ex_texts": {
            "stairs": "5 қабатты секциялық тұрғын үй, III сынып. Баспалдақ маршының ені 0,9 м, марш еңісі 1:1,75, "
                      "қабат биіктігі 3 м. Л1 типті бір баспалдақ торы. Подъезге кіретін есіктің ені 0,8 м.",
            "flat": "IV сыныпты тұрғын үйдегі екі бөлмелі пәтер. Төбе биіктігі 2,45 м. Ас үй ауданы 7 м2, "
                    "жатын бөлме ауданы 9,5 м2, жатын бөлменің ені 2,6 м, қонақ бөлменің ені 3,2 м, дәліз биіктігі 2,2 м.",
            "ramp": "Тұрғын үйге пандусы бар кіреберіс. Пандус еңісі 1:12, көтерілу биіктігі 0,9 м, пандус ені 1,0 м, "
                    "кіреберіс алдындағы алаң 1,8 х 1,8 м, кіреберіс есігінің ені 0,9 м, табалдырық 2 см.",
            "nolift": "9 қабатты III сыныпты тұрғын үй, жоғарғы қабат еденінің белгісі 24 м. Лифт қарастырылмаған. "
                      "Қабаттағы пәтерлердің жалпы ауданы 520 м2, бір баспалдақ торы. Жалпы дәліздің ені 1,1 м.",
        },
        "param_names": {
            "Этажность": "Қабат саны", "Ширина лестничного марша": "Баспалдақ маршының ені",
            "Высота этажа": "Қабат биіктігі", "Высота помещений (потолка)": "Бөлме (төбе) биіктігі",
            "Высота коридора": "Дәліз биіктігі", "Ширина коридора": "Дәліз ені",
            "Ширина двери / выхода": "Есік / шығу ені", "Уклон пандуса": "Пандус еңісі",
            "Ширина пандуса": "Пандус ені", "Высота порога": "Табалдырық биіктігі",
            "Площадь кухни": "Ас үй ауданы", "Площадь спальни": "Жатын бөлме ауданы",
            "Площадь квартир на этаже": "Қабаттағы пәтерлер ауданы", "Высота ограждения": "Қоршау биіктігі",
            "Высота здания / отметка верхнего этажа": "Ғимарат биіктігі / жоғарғы қабат белгісі",
        },
    },
    "en": {
        "label": "Eng",
        "ai_lang": "английском",
        "eyebrow": "📐 NormaCheck · team Algoritmica",
        "title": "Design check against Kazakhstan building codes",
        "intro": "Describe a design solution with its dimensions — the assistant finds the relevant clauses of "
                 "Kazakhstan building codes (SP RK, SN RK), compares the design with them and shows violations "
                 "with clause references and how to fix them.",
        "chip_clauses": "{n} code clauses", "chip_docs": "{n} Kazakhstan documents", "chip_ai": "AI: Google Gemini",
        "step1": "What we check", "step2": "Project description", "step3": "AI report", "step4": "Follow-up questions",
        "examples": "**Examples** (click to fill in):",
        "placeholder": "For example: 5-storey residential building, stair flight width 0.9 m, floor height 3 m",
        "pdf_note": "PDF upload is planned for the next stage (KT 4). For now — text description.",
        "check": "🔍 Check",
        "empty": "Please describe the design solution or choose an example first.",
        "running": "Checking…",
        "searching": "Searching the knowledge base for relevant SN RK and SP RK clauses…",
        "found": "Clauses found: {n}. Sending them to the AI together with the description…",
        "done": "Check complete", "error": "AI error", "model": "Model",
        "params": "Recognised parameters", "param_col": "Parameter", "value_col": "Value",
        "no_params": "No numeric parameters recognised — the AI works with the description text.",
        "clauses": "Code clauses found ({n})", "open_doc": "Open document",
        "download": "💾 Download report (.md)",
        "chat": "For example: why is a 0.9 m stair flight a violation?",
        "sb_caption": "AI assistant for checking design solutions against Kazakhstan codes · team Algoritmica",
        "sb_kb": "**Knowledge base**", "sb_points": "cl.",
        "sb_total": "Total clauses: {n}. Source: official state fund of technical standards (EGFNTD).",
        "sb_history": "**Check history**", "sb_viol": "violations",
        "sb_disclaimer": "The assistant does not replace expert review. The final decision is made by a specialist.",
        "md_title": "NormaCheck report", "md_date": "Date", "md_type": "Check type",
        "md_desc": "Project description", "md_report": "Report", "md_clauses": "Code clauses used",
        "md_footer": "Report prepared by AI (Google Gemini); it must be reviewed by a specialist.",
        "types": {
            "Жилой многоквартирный дом (общая проверка)": "Multi-apartment residential building (general check)",
            "Лестницы и эвакуация": "Stairs and evacuation",
            "Квартира: комнаты, кухня, высота": "Apartment: rooms, kitchen, height",
            "Вход, пандус, доступность (МГН)": "Entrance, ramp, accessibility for people with limited mobility",
            "Лифты и лифтовые холлы": "Lifts and lift lobbies",
        },
        "ex_names": {"stairs": "Stairs in a 5-storey building", "flat": "Apartment",
                     "ramp": "Entrance ramp", "nolift": "9-storey building without a lift"},
        "ex_texts": {
            "stairs": "5-storey sectional residential building, class III. Stair flight width 0.9 m, flight slope 1:1.75, "
                      "floor height 3 m. One staircase of type L1. Entrance door width 0.8 m.",
            "flat": "Two-room apartment in a class IV residential building. Ceiling height 2.45 m. Kitchen area 7 m2, "
                    "bedroom area 9.5 m2, bedroom width 2.6 m, living room width 3.2 m, corridor height 2.2 m.",
            "ramp": "Entrance to a residential building with a ramp. Ramp slope 1:12, rise 0.9 m, ramp width 1.0 m, "
                    "landing in front of the entrance 1.8 x 1.8 m, entrance door width 0.9 m, threshold 2 cm.",
            "nolift": "9-storey class III residential building, top floor level 24 m. No lift provided. "
                      "Total apartment area per floor 520 m2, one staircase. Common corridor width 1.1 m.",
        },
        "param_names": {
            "Этажность": "Number of storeys", "Ширина лестничного марша": "Stair flight width",
            "Высота этажа": "Floor height", "Высота помещений (потолка)": "Room (ceiling) height",
            "Высота коридора": "Corridor height", "Ширина коридора": "Corridor width",
            "Ширина двери / выхода": "Door / exit width", "Уклон пандуса": "Ramp slope",
            "Ширина пандуса": "Ramp width", "Высота порога": "Threshold height",
            "Площадь кухни": "Kitchen area", "Площадь спальни": "Bedroom area",
            "Площадь квартир на этаже": "Apartment area per floor", "Высота ограждения": "Guardrail height",
            "Высота здания / отметка верхнего этажа": "Building height / top floor level",
        },
    },
}


def clean(text: str) -> str:
    """Убирает HTML-переносы <br>, которые ИИ иногда ставит в таблицу: Streamlit показывает их как текст."""
    return re.sub(r"\s*[;,]?\s*<br\s*/?>\s*", "; ", text, flags=re.IGNORECASE)


def secret(name: str, default: str = "") -> str:
    try:
        return st.secrets.get(name, os.getenv(name, default))
    except Exception:
        return os.getenv(name, default)


def with_language(system: str, lang: str) -> str:
    """Для казахского и английского добавляет к промпту указание языка ответа. Русский промпт не меняется."""
    name = LANG[lang]["ai_lang"]
    if not name:
        return system
    return (system + f"\n\nЯЗЫК ОТВЕТА: пиши весь ответ на {name} языке — заголовки разделов, таблицу, "
            "статусы, объяснения и последнюю строку. Названия документов и номера пунктов (СП РК, СН РК, [ID]) "
            "оставляй как есть.")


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

/* Переключатель языка */
div[role="radiogroup"] { justify-content: flex-end; gap: 6px; }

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
ss.setdefault("lang", "ru")
ss.setdefault("desc", "")
ss.setdefault("otype", list(OBJECT_TYPES)[0])
ss.setdefault("result", None)
ss.setdefault("chat", [])
ss.setdefault("history", [])

# ---------- Переключатель языка ----------
_, lang_col = st.columns([5, 2])
with lang_col:
    st.radio("Язык / Тіл / Language", list(LANG), key="lang", horizontal=True,
             format_func=lambda k: LANG[k]["label"], label_visibility="collapsed")
T = LANG[ss.lang]


def use_example(key: str):
    ss.otype, ss.desc = EXAMPLE_TYPES[key], LANG[ss.lang]["ex_texts"][key]


# ---------- Боковая панель ----------
with st.sidebar:
    st.markdown("## 📐 NormaCheck")
    st.caption(T["sb_caption"])
    st.markdown(T["sb_kb"])
    for code, d in docs.items():
        n = sum(1 for c in all_clauses if c.doc == code)
        st.markdown(f"- [{code}]({d['url']}) «{d['title']}» — {n} {T['sb_points']}")
    st.caption(T["sb_total"].format(n=len(all_clauses)))
    if ss.history:
        st.markdown(T["sb_history"])
        for i, h in enumerate(reversed(ss.history[-5:])):
            st.caption(f"{h['time']} · {T['types'][h['otype']]} · {T['sb_viol']}: {h['violations']}")
    st.divider()
    st.caption(T["sb_disclaimer"])

# ---------- Шаг 1–2: ввод ----------
st.markdown(
    f"""<div class="nc-hero">
<div class="nc-eyebrow">{T['eyebrow']}</div>
<h1>{T['title']}</h1>
<p>{T['intro']}</p>
<div class="nc-chips"><span class="nc-chip">{T['chip_clauses'].format(n=len(all_clauses))}</span><span class="nc-chip">{T['chip_docs'].format(n=len(docs))}</span><span class="nc-chip">{T['chip_ai']}</span></div>
</div>""",
    unsafe_allow_html=True,
)

step("1", T["step1"])
st.selectbox("Тип проверки", list(OBJECT_TYPES), key="otype", label_visibility="collapsed",
             format_func=lambda k: T["types"][k])

st.markdown(T["examples"])
cols = st.columns(len(EXAMPLE_KEYS))
for col, key in zip(cols, EXAMPLE_KEYS):
    col.button(T["ex_names"][key], on_click=use_example, args=(key,), key=f"ex_{key}")

step("2", T["step2"])
st.text_area(
    "Описание", key="desc", height=140, label_visibility="collapsed",
    placeholder=T["placeholder"],
)
st.caption(T["pdf_note"])

check = st.button(T["check"], type="primary", key="check_btn")
if check and not ss.desc.strip():
    st.warning(T["empty"])
    check = False

# ---------- Шаг 3–4: поиск + ИИ ----------
if check:
    ss.chat = []
    with st.status(T["running"], expanded=True) as status:
        st.write(T["searching"])
        found, params, topics = retriever.retrieve(ss.desc, ss.otype)
        clauses = [c for c, _ in found]
        if ss.lang != "ru":
            # Описание не на русском: поиск по словам находит меньше, поэтому добавляем пункты по типу проверки
            have = {c.id for c in clauses}
            clauses += [c for c in all_clauses if c.topic in OBJECT_TYPES[ss.otype] and c.id not in have]
        st.write(T["found"].format(n=len(clauses)))
        prompt = build_prompt(ss.desc, ss.otype, clauses, params)
        try:
            report, model_used = generate(prompt, with_language(SYSTEM_PROMPT, ss.lang),
                                          secret("GEMINI_API_KEY"), secret("GEMINI_MODEL") or None)
            status.update(label=T["done"], state="complete", expanded=False)
        except LLMError as e:
            status.update(label=T["error"], state="error")
            st.error(str(e))
            report, model_used = None, None
    if report:
        report = clean(report)
        violations = sum(1 for line in report.splitlines() if line.lstrip().startswith("|") and "❌" in line)
        ss.result = dict(desc=ss.desc, otype=ss.otype, params=params, clauses=clauses,
                         prompt=prompt, report=report, model=model_used, lang=ss.lang,
                         time=datetime.now(KZ_TZ).strftime("%d.%m.%Y %H:%M"))
        ss.history.append({"time": ss.result["time"], "otype": ss.otype, "violations": violations})

res = ss.result
if res:
    left, right = st.columns([3, 2])
    with left:
        step("3", T["step3"])
        with st.container(border=True):
            st.markdown(res["report"])
            st.caption(f"{T['model']}: {res['model']} · {res['time']}")
    with right:
        st.markdown(f"### {T['params']}")
        if res["params"]:
            st.table([{T["param_col"]: T["param_names"].get(p["name"], p["name"]),
                       T["value_col"]: f"{p['value']} {p['unit']}".strip()} for p in res["params"]])
        else:
            st.info(T["no_params"])
        st.markdown(f"### {T['clauses'].format(n=len(res['clauses']))}")
        for c in res["clauses"]:
            with st.expander(f"[{c.id}] {c.ref()}"):
                st.write(c.text)
                st.markdown(f"[{T['open_doc']}]({c.url}) · «{c.doc_title}»")

    # ---------- Шаг 5: сохранение и уточнения ----------
    md = (
        f"# {T['md_title']}\n\n{T['md_date']}: {res['time']}\n\n{T['md_type']}: {T['types'][res['otype']]}\n\n"
        f"## {T['md_desc']}\n{res['desc']}\n\n## {T['md_report']}\n{res['report']}\n\n## {T['md_clauses']}\n"
        + "\n".join(f"- [{c.id}] {c.ref()} — {c.text} ({c.url})" for c in res["clauses"])
        + f"\n\n---\n{T['md_footer']}\n"
    )
    st.download_button(T["download"], md, file_name="normacheck_report.md", mime="text/markdown")

    step("4", T["step4"])
    for m in ss.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    q = st.chat_input(T["chat"])
    if q:
        ss.chat.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            try:
                ans, _ = generate(build_followup(q, res["prompt"], res["report"], ss.chat[:-1]),
                                  with_language(FOLLOWUP_PROMPT, ss.lang),
                                  secret("GEMINI_API_KEY"), secret("GEMINI_MODEL") or None)
            except LLMError as e:
                ans = f"{T['error']}: {e}"
            ans = clean(ans)
            st.markdown(ans)
        ss.chat.append({"role": "assistant", "content": ans})
