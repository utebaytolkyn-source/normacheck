"""Проверки ядра без интернета: база норм, распознавание параметров, поиск пунктов, промпт.
Запуск: python -m pytest tests  (или python tests/test_core.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import OBJECT_TYPES, Retriever, build_prompt, extract_parameters, load_kb  # noqa: E402

clauses, docs = load_kb()
R = Retriever(clauses)


def ids(found):
    return {c.id for c, _ in found}


def test_kb_integrity():
    assert len(clauses) >= 30
    assert len({c.id for c in clauses}) == len(clauses), "id пунктов должны быть уникальны"
    for c in clauses:
        assert c.doc in docs and c.url.startswith("https://") and c.text


def test_params_stairs():
    p = {x["name"]: x for x in extract_parameters("5-этажный жилой дом, ширина лестничного марша 0,9 м, высота этажа 3 м")}
    assert p["Этажность"]["value"] == "5"
    assert p["Ширина лестничного марша"]["value"] == "0.9" and p["Ширина лестничного марша"]["unit"] == "м"
    assert p["Высота этажа"]["value"] == "3"


def test_params_ramp_and_kitchen():
    p = {x["name"]: x for x in extract_parameters("Уклон пандуса 1:12, ширина пандуса 1,0 м, площадь кухни 7 м2, порог 2 см")}
    assert p["Уклон пандуса"]["value"] == "1:12"
    assert p["Ширина пандуса"]["value"] == "1.0"
    assert p["Площадь кухни"]["value"] == "7" and p["Площадь кухни"]["unit"] == "м²"
    assert p["Высота порога"]["value"] == "2" and p["Высота порога"]["unit"] == "см"


def test_retrieve_stairs():
    found, _, _ = R.retrieve("5-этажный жилой дом, ширина лестничного марша 0,9 м", "Лестницы и эвакуация")
    assert {"ЖЗ-01", "ПБ-04"} <= ids(found)


def test_retrieve_ramp():
    found, _, _ = R.retrieve("Уклон пандуса 1:12, высота подъёма 0,9 м, ширина пандуса 1,0 м", "Вход, пандус, доступность (МГН)")
    assert {"МГН-01", "МГН-02"} <= ids(found)


def test_retrieve_lift():
    found, _, _ = R.retrieve("9-этажный дом III класса, отметка пола верхнего этажа 24 м, лифт не предусмотрен",
                             "Жилой многоквартирный дом (общая проверка)")
    assert "ЖЗ-04" in ids(found)


def test_retrieve_apartment():
    found, _, _ = R.retrieve("Высота потолка 2,45 м, площадь кухни 7 м2, площадь спальни 9,5 м2", "Квартира: комнаты, кухня, высота")
    assert {"ЖЗ-02", "ЖЗ-09", "ЖЗ-11"} <= ids(found)


def test_retrieve_door_width():
    found, _, _ = R.retrieve("5-этажный дом, ширина лестничного марша 0,9 м, ширина входной двери в подъезд 0,8 м", "Лестницы и эвакуация")
    assert {"ЖЗ-01", "ПБ-02"} <= ids(found)


def test_prompt_contains_clauses():
    found, params, _ = R.retrieve("ширина лестничного марша 0,9 м", list(OBJECT_TYPES)[1])
    prompt = build_prompt("ширина лестничного марша 0,9 м", list(OBJECT_TYPES)[1], [c for c, _ in found], params)
    assert "[ЖЗ-01]" in prompt and "0.9 м" in prompt


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
