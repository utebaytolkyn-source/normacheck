"""Ядро ассистента: база норм, распознавание параметров, поиск пунктов, сборка промпта.

Модуль не зависит от Streamlit и Gemini, поэтому его можно проверять тестами.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KB_PATH = Path(__file__).parent / "data" / "norms_kb.json"

# Что пользователь выбирает в интерфейсе -> какие темы базы норм подтягивать всегда
OBJECT_TYPES = {
    "Жилой многоквартирный дом (общая проверка)": ["лестницы", "высота помещений", "лифты", "эвакуация", "коридоры"],
    "Лестницы и эвакуация": ["лестницы", "эвакуация", "ограждения"],
    "Квартира: комнаты, кухня, высота": ["площади помещений", "высота помещений"],
    "Вход, пандус, доступность (МГН)": ["доступность", "входы"],
    "Лифты и лифтовые холлы": ["лифты"],
}

# Параметр -> (регулярное выражение подписи, темы базы, которые он затрагивает)
PARAM_PATTERNS = [
    ("Этажность", r"(\d{1,3})\s*[-–]?\s*(?:х\s*)?этаж", ["лифты", "лестницы", "эвакуация"]),
    ("Ширина лестничного марша", r"ширин\w*\s+(?:лестничн\w*\s+)?марш\w*", ["лестницы"]),
    ("Высота этажа", r"высот\w*\s+этаж\w*", ["высота помещений"]),
    ("Высота помещений (потолка)", r"высот\w*\s+(?:потол\w*|помещени\w*|комнат\w*)", ["высота помещений"]),
    ("Высота коридора", r"высот\w*\s+(?:внутриквартирн\w*\s+)?коридор\w*", ["высота помещений"]),
    ("Ширина коридора", r"ширин\w*\s+(?:общ\w*\s+|внеквартирн\w*\s+)?коридор\w*", ["коридоры", "эвакуация"]),
    ("Ширина двери / выхода", r"ширин\w*\s+(?:входн\w*\s+|эвакуационн\w*\s+)?(?:двер\w*|выход\w*|проём\w*|проем\w*)", ["эвакуация", "доступность"]),
    ("Уклон пандуса", r"уклон\w*\s+пандус\w*", ["доступность"]),
    ("Ширина пандуса", r"ширин\w*\s+пандус\w*", ["доступность"]),
    ("Высота порога", r"(?:высот\w*\s+)?порог\w*", ["доступность"]),
    ("Площадь кухни", r"(?:площад\w*\s+)?кухн\w*", ["площади помещений"]),
    ("Площадь спальни", r"(?:площад\w*\s+)?спальн\w*", ["площади помещений"]),
    ("Площадь квартир на этаже", r"площад\w*\s+квартир\s+на\s+этаже", ["эвакуация"]),
    ("Высота ограждения", r"высот\w*\s+ограждени\w*", ["ограждения"]),
    ("Высота здания / отметка верхнего этажа", r"(?:высот\w*\s+здани\w*|отметк\w*\s+(?:пола\s+)?верхн\w*\s+этаж\w*)", ["лифты", "лестницы"]),
]

NUMBER_RE = r"(\d+(?:[.,]\d+)?)\s*(м²|м2|кв\.?\s*м|мм|см|м|%)?"
# Для уклона «1:12»
RATIO_RE = r"(1\s*:\s*\d+(?:[.,]\d+)?)"

# Слова, которые указывают на тему, даже без числа
TOPIC_HINTS = {
    "лестниц": "лестницы", "марш": "лестницы", "ступен": "лестницы",
    "лифт": "лифты", "пандус": "доступность", "инвалид": "доступность", "колясоч": "доступность",
    "коридор": "коридоры", "эвакуац": "эвакуация", "выход": "эвакуация",
    "кухн": "площади помещений", "спальн": "площади помещений", "гостин": "площади помещений",
    "потол": "высота помещений", "балкон": "ограждения", "лоджи": "ограждения", "ограждени": "ограждения",
    "крыльц": "входы", "порог": "доступность",
}


@dataclass
class Clause:
    id: str
    doc: str
    clause: str
    topic: str
    keywords: str
    text: str
    doc_title: str = ""
    url: str = ""

    def ref(self) -> str:
        return f"{self.doc}, {self.clause}"

    def as_context(self) -> str:
        return f"[{self.id}] {self.doc} «{self.doc_title}», {self.clause}: {self.text}"


def load_kb(path: Path = KB_PATH) -> tuple[list[Clause], dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    docs = data["documents"]
    clauses = []
    for c in data["clauses"]:
        d = docs[c["doc"]]
        clauses.append(Clause(**c, doc_title=d["title"], url=d["url"]))
    return clauses, docs


def _norm_number(raw: str) -> str:
    return raw.replace(",", ".")


def extract_parameters(text: str) -> list[dict]:
    """Находит в описании проекта числовые параметры: «ширина марша 0,9 м» -> {name, value, unit}."""
    found = []
    low = text.lower()
    for name, label_re, topics in PARAM_PATTERNS:
        if name == "Этажность":
            m = re.search(label_re, low)
            if m:
                found.append({"name": name, "value": m.group(1), "unit": "эт.", "topics": topics})
            continue
        for m in re.finditer(label_re, low):
            tail = low[m.end(): m.end() + 45]
            ratio = re.match(r"[^0-9]{0,25}?" + RATIO_RE, tail)
            num = re.match(r"[^0-9]{0,25}?" + NUMBER_RE, tail)
            if ratio and name == "Уклон пандуса":
                found.append({"name": name, "value": ratio.group(1).replace(" ", ""), "unit": "", "topics": topics})
                break
            if num:
                unit = (num.group(2) or "").replace("кв. м", "м²").replace("кв.м", "м²").replace("м2", "м²")
                found.append({"name": name, "value": _norm_number(num.group(1)), "unit": unit, "topics": topics})
                break
    return found


def detect_topics(text: str, params: list[dict]) -> set[str]:
    low = text.lower()
    topics = {t for p in params for t in p["topics"]}
    for stem, topic in TOPIC_HINTS.items():
        if stem in low:
            topics.add(topic)
    return topics


class Retriever:
    """Поиск пунктов норм по смыслу: TF-IDF по буквенным n-граммам (устойчив к падежам русского языка)."""

    def __init__(self, clauses: list[Clause]):
        self.clauses = clauses
        corpus = [f"{c.topic} {c.keywords} {c.text}".lower() for c in clauses]
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.matrix = self.vec.fit_transform(corpus)

    def search(self, query: str, top_k: int = 6) -> list[tuple[Clause, float]]:
        q = self.vec.transform([query.lower()])
        scores = cosine_similarity(q, self.matrix)[0]
        order = scores.argsort()[::-1][:top_k]
        return [(self.clauses[i], float(scores[i])) for i in order if scores[i] > 0.02]

    def retrieve(self, description: str, object_type: str, top_k: int = 8, max_total: int = 20):
        """Возвращает пункты норм: найденные поиском + обязательные по темам объекта и параметров."""
        params = extract_parameters(description)
        topics = detect_topics(description, params)
        topics |= set(OBJECT_TYPES.get(object_type, []))

        query = " ".join([description, object_type] + [p["name"] for p in params])
        hits = self.search(query, top_k=top_k)

        selected: dict[str, tuple[Clause, float]] = {c.id: (c, s) for c, s in hits}
        # Добавляем пункты по темам, если описание явно про них, а поиск их не поднял
        explicit_topics = detect_topics(description, params)
        for c in self.clauses:
            if c.topic in explicit_topics and c.id not in selected:
                selected[c.id] = (c, 0.0)

        result = sorted(selected.values(), key=lambda x: -x[1])[:max_total]
        return result, params, topics


SYSTEM_PROMPT = """Ты — эксперт по строительным нормам Республики Казахстан и помощник студентов и начинающих проектировщиков.
Твоя задача — сравнить описание проектного решения ТОЛЬКО с приведёнными пунктами норм и составить отчёт.

Правила:
1. Используй только пункты из блока «ПУНКТЫ НОРМ». Не придумывай нормы, номера пунктов и числа, которых там нет.
2. Каждый вывод подтверждай ссылкой в квадратных скобках на id пункта, например [ЖЗ-01], и называй документ и пункт.
3. Для каждого параметра проекта укажи статус: «❌ Нарушение», «✅ Соответствует» или «⚠️ Недостаточно данных».
4. Для нарушения напиши: что требует норма, что в проекте, почему это опасно или важно (1–2 предложения простым языком), как исправить (конкретное значение).
5. Если к одному параметру относятся несколько пунктов, применяй более строгий и объясни почему.
6. Если для проверки параметра в приведённых пунктах нет нормы, прямо напиши: «В базе знаний нет пункта для этого параметра — данных недостаточно».
7. Если в описании не хватает данных (например, не указан класс жилья или тип здания), скажи, какие данные нужны, и проверь по наиболее вероятному варианту, явно назвав это допущением.
8. Отвечай на русском языке, кратко и по делу. В конце добавь строку: «Отчёт подготовлен ИИ и требует проверки специалистом».

Формат ответа (Markdown):
### Итог
Одна-две строки: сколько нарушений, главное.
### Проверка по параметрам
| Параметр | В проекте | Требование нормы | Пункт | Статус |
### Нарушения и как исправить
Нумерованный список по схеме: нарушение → пункт нормы → объяснение → как исправить.
### Чего не хватает для полной проверки
Список (если всё есть — напиши «—»).
"""


def build_prompt(description: str, object_type: str, clauses: list[Clause], params: list[dict]) -> str:
    params_txt = "\n".join(f"- {p['name']}: {p['value']} {p['unit']}".rstrip() for p in params) or "- (система не распознала числовых параметров)"
    norms_txt = "\n".join(c.as_context() for c in clauses)
    return (
        f"ТИП ПРОВЕРКИ: {object_type}\n\n"
        f"ОПИСАНИЕ ПРОЕКТНОГО РЕШЕНИЯ:\n{description.strip()}\n\n"
        f"ПАРАМЕТРЫ, КОТОРЫЕ РАСПОЗНАЛА СИСТЕМА (сверь с описанием):\n{params_txt}\n\n"
        f"ПУНКТЫ НОРМ (единственный источник для проверки):\n{norms_txt}\n"
    )


FOLLOWUP_PROMPT = """Ты продолжаешь консультацию по уже составленному отчёту. Отвечай только на основе пунктов норм ниже и отчёта.
Если для ответа нужной нормы нет, честно скажи, что в базе знаний её нет. Ссылайся на пункты в формате [ID]. Отвечай кратко, на языке вопроса (русский или казахский)."""


def build_followup(question: str, base_prompt: str, report: str, history: list[dict]) -> str:
    hist = "\n".join(f"{'Пользователь' if h['role'] == 'user' else 'Ассистент'}: {h['content']}" for h in history[-6:])
    return f"{base_prompt}\n\nОТЧЁТ:\n{report}\n\nПРЕДЫДУЩИЕ ВОПРОСЫ:\n{hist or '—'}\n\nНОВЫЙ ВОПРОС: {question}"
