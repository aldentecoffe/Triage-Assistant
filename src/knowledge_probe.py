"""Проверенная и отклонённая альтернатива: сигнальный лексикон вместо политики.

Зачем этот модуль. На защите ЛР 12 первым вопросом будет: «почему слой знаний не
подсказывает причину по словам, ведь таблицы сигналов уже написаны в инструкции
ЛР 6». Ответ должен быть проверяемым, а не риторическим. Здесь считается тот
самый вариант и показывается, почему он не принят:

* покрытие и точность подсказки на validation;
* согласие с действующим классификатором;
* как часто расхождение совпадает с ошибкой модели.

Маркеры взяты из таблиц §4–5 `docs/lab6/annotation_guideline.md` (сигналы услуги
и примеры причин) и заморожены списком ниже. Список не подбирался по validation,
но сами таблицы инструкции писались по тому же сгенерированному корпусу: поэтому
высокая точность здесь означает согласие с формулировками генератора, а не
обобщение на реальные обращения. Это и есть причина отказа.

Запуск из корня репозитория:
    python src/knowledge_probe.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from alpha_core import AlphaService, load_config

RESULTS_DIR = Path("docs/lab12/results")
VALIDATION_FILE = "data/processed/incidents_validation_v1.1.csv"

# Сигналы из таблиц инструкции §4–5. Список заморожен: изменение списка — новая
# версия проверки, иначе цифры в документах перестанут воспроизводиться.
CAUSE_SIGNALS: dict[str, list[str]] = {
    "change": [
        "после релиз",
        "после обновл",
        "после миграц",
        "ротаци",
        "изменени",
        "новый билд",
        "конфигурац",
        "правил",
        "сертификат",
        "справочник",
    ],
    "capacity": [
        "лимит",
        "квот",
        "пул",
        "очеред",
        "заполнен",
        "исчерпан",
        "не успева",
        "перегруз",
        "cpu",
        "100 %",
        "свободных адрес",
        "нагрузк",
    ],
    "hardware": [
        "вышел из строя",
        "вышла из строя",
        "выпал из кластер",
        "линейн",
        "питани",
        "оборудован",
        "диск",
        "нода",
        "карта",
    ],
    "software": [
        "падает",
        "сбрасыва",
        "утечк",
        "некорректн",
        "считает с ошибк",
        "дефект",
        "исключени",
        "зависа",
        "ошибк",
    ],
    "network": ["bgp", "ttl", "маршрут", "потери пакет", "линк", "fib", "транзитн", "зацикл", "сесси", "трафик"],
    "external_dep": [
        "внешн",
        "поставщик",
        "провайдер",
        "платежн",
        "платёжн",
        "шлюз",
        "crm",
        "адаптер",
        "sms",
        "смс",
        "api",
        "подрядчик",
    ],
}

COMPILED = {
    cause: [re.compile(r"(?<![\w-])" + re.escape(marker)) for marker in markers]
    for cause, markers in CAUSE_SIGNALS.items()
}


def hint(text: str) -> tuple[str | None, list[str]]:
    """Причина по самому частому набору сработавших маркеров; ничья — по алфавиту."""
    low = text.lower()
    hits = {
        cause: [pattern.pattern for pattern in patterns if pattern.search(low)]
        for cause, patterns in COMPILED.items()
    }
    hits = {cause: markers for cause, markers in hits.items() if markers}
    if not hits:
        return None, []
    best = sorted(hits, key=lambda cause: (-len(hits[cause]), cause))[0]
    return best, hits[best]


def measure(config: Mapping[str, Any], validation_path: Path = Path(VALIDATION_FILE)) -> dict[str, Any]:
    if not validation_path.exists():
        raise SystemExit(f"нет файла {validation_path}: сначала соберите набор")
    frame = pd.read_csv(validation_path)
    service = AlphaService.from_files(config)
    if service.labels is None:
        raise SystemExit("нет файла меток: сначала выполните python src/alpha_api.py build")

    rows: list[dict[str, Any]] = []
    for row in frame.itertuples(index=False):
        text = str(row.description)
        label, matches = hint(text)
        vector = service._vectorizer.transform([text])  # noqa: SLF001 - тот же вход, что у сервиса
        predicted, _confidence = service._predict(service.labels["cause_model"], vector)  # noqa: SLF001
        rows.append(
            {
                "incident_id": str(row.incident_id),
                "gold": str(row.root_cause),
                "hint": label,
                "matched": matches,
                "model": predicted,
            }
        )

    fired = [row for row in rows if row["hint"] is not None]
    both = [row for row in fired if row["model"] is not None]
    agree = [row for row in both if row["hint"] == row["model"]]
    conflict = [row for row in both if row["hint"] != row["model"]]

    per_cause: dict[str, Any] = {}
    for cause in sorted(CAUSE_SIGNALS):
        subset = [row for row in fired if row["gold"] == cause]
        per_cause[cause] = {
            "gold_cards": sum(1 for row in rows if row["gold"] == cause),
            "hint_fired": len(subset),
            "hint_correct": sum(1 for row in subset if row["hint"] == cause),
        }

    def accuracy(items: list[dict[str, Any]], key: str) -> float | None:
        values = [row for row in items if row[key] is not None]
        if not values:
            return None
        return round(sum(1 for row in values if row[key] == row["gold"]) / len(values), 6)

    payload = {
        "lab": 12,
        "why": "проверка альтернативы «подсказывать причину по словам» перед отказом от неё",
        "queries": len(rows),
        "validation_file": str(validation_path),
        "lexicon_version": "probe-1.0",
        "signals": {cause: len(markers) for cause, markers in CAUSE_SIGNALS.items()},
        "coverage": round(len(fired) / len(rows), 6) if rows else None,
        "hint_accuracy": accuracy(fired, "hint"),
        "model_accuracy": accuracy(rows, "model"),
        "model_accuracy_on_fired": accuracy(fired, "model"),
        "fired": len(fired),
        "agreement": round(len(agree) / len(both), 6) if both else None,
        "conflict": {
            "count": len(conflict),
            "model_error_share": (
                round(sum(1 for row in conflict if row["model"] != row["gold"]) / len(conflict), 6)
                if conflict
                else None
            ),
        },
        "agreement_block": {
            "count": len(agree),
            "model_error_share": (
                round(sum(1 for row in agree if row["model"] != row["gold"]) / len(agree), 6) if agree else None
            ),
        },
        "per_cause": per_cause,
        "verdict": "rejected",
        "verdict_reason": (
            "точность подсказки измеряет согласие с формулировками того же генератора; "
            "принять её за метку значило бы выдать пересказ таблиц инструкции за работу модели"
        ),
    }
    return payload


def markdown(payload: Mapping[str, Any]) -> str:
    def fmt(value: Any, digits: int = 3) -> str:
        if value is None:
            return "—"
        return f"{float(value):.{digits}f}".replace(".", ",")

    lines = [
        "# Проверенная альтернатива: сигнальный лексикон",
        "",
        "Документ собран командой `python src/knowledge_probe.py`. Это не принятый слой знаний, "
        "а измеренный вариант, от которого лабораторная отказывается; цифры нужны, чтобы отказ "
        "был решением, а не вкусовым утверждением.",
        "",
        "| Показатель | Значение |",
        "|---|---|",
        f"| Карточек validation | {payload['queries']} |",
        f"| Подсказка сработала | {fmt(payload['coverage'])} ({payload['fired']} карточек) |",
        f"| Точность подсказки на сработавших | {fmt(payload['hint_accuracy'])} |",
        f"| Точность модели на тех же {payload['fired']} карточках | {fmt(payload['model_accuracy_on_fired'])} |",
        f"| Точность модели на всех {payload['queries']} карточках | {fmt(payload['model_accuracy'])} |",
        f"| Согласие подсказки и модели | {fmt(payload['agreement'])} |",
        f"| Доля ошибок модели при расхождении | {fmt(payload['conflict']['model_error_share'])} |",
        f"| Доля ошибок модели при согласии | {fmt(payload['agreement_block']['model_error_share'])} |",
        "",
        "## Почему вариант отклонён",
        "",
        "Точность подсказки выше, чем у модели, и расхождение почти всегда означает ошибку модели. "
        "Именно поэтому вариант выглядит соблазнительно — и именно поэтому он опасен: маркеры взяты "
        "из таблиц §4–5 инструкции ЛР 6, а эти таблицы писались по тому же сгенерированному корпусу. "
        "Замер показывает согласие двух пересказов одного источника, а не способность понимать "
        "реальные обращения. Принять подсказку за метку значило бы заменить модель словарём и "
        "потерять то немногое, что модель делает сама: обобщение по словарю TF-IDF.",
        "",
        "## Что из этого следует для слоя знаний",
        "",
        "Измерение поддерживает решение ЛР 12: в расчёт идёт не подсказка причины, а политика — "
        "допуск, маршрут, полномочия меток и правила удержания. Она не улучшает F1 и не должна: "
        "её работа — не дать слабой метке уйти в маршрут без человека.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Замер отклонённой альтернативы ЛР 12")
    parser.add_argument("--config", default="config/alpha.json")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    payload = measure(config)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "lexicon_probe.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (RESULTS_DIR / "lexicon_probe.md").write_text(markdown(payload) + "\n", encoding="utf-8")
    print(
        "lexicon probe:",
        f"покрытие {payload['coverage']}",
        f"точность {payload['hint_accuracy']}",
        f"модель {payload['model_accuracy']}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
