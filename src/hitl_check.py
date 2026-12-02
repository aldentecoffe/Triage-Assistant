"""Измерение ЛР 12 и два демонстрационных случая.

Команды (из корня репозитория):

    python src/hitl_check.py measure   # замер удержаний и качества на validation
    python src/hitl_check.py demo      # правка и эскалация через HTTP, без живого порта
    python src/hitl_check.py figure    # схема потока docs/lab12/figures/feedback_flow.png
    python src/hitl_check.py all        # всё перечисленное

Замер отвечает на вопрос, который нельзя решить прозой: удерживает ли система
именно те ответы, где ошибается. Правило проверки зафиксировано до прогона:

    если доля ошибок на удержанных ответах выше, чем на выпущенных, меньше чем
    на 0,10 — правило удержания считается информационным, а не гейтом.

Второй исход тоже годится в отчёт: значит система не умеет локализовать свою
ошибку, и это надо сказать, а не подгонять порог.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.sparse import vstack

sys.path.insert(0, str(Path(__file__).resolve().parent))

from alpha_core import (
    ALPHA_VERSION,
    AlphaService,
    FeedbackLog,
    build_from_config,  # noqa: F401 - команда build остаётся в alpha_api
    load_config,
    path_of,
)
from alpha_api import NORMAL_REQUEST, create_app  # noqa: E402
from knowledge_layer import DEFAULT_KNOWLEDGE_PATH, KnowledgeLayer  # noqa: E402
from review_store import ReviewStore  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path("docs/lab12/results")
FIGURES_DIR = Path("docs/lab12/figures")
VALIDATION_FILE = "data/processed/incidents_validation_v1.1.csv"
LABELS = ("severity", "service", "root_cause")
HOLD_GAP = 0.10
RULE_TEXT = (
    "доля ошибок на удержанных ответах должна быть выше, чем на выпущенных, "
    "не меньше чем на 0,10; иначе удержание информационное, а не гейт"
)


# --- служебное ------------------------------------------------------------


def _service(config: Mapping[str, Any], journal: Path) -> AlphaService:
    run_config = dict(config)
    run_config["paths"] = dict(config["paths"])
    run_config["paths"]["feedback_log"] = str(journal / "feedback.jsonl")
    return AlphaService.from_files(run_config)


def _label(block: Any) -> str | None:
    if isinstance(block, Mapping) and block.get("label") is not None:
        return str(block["label"])
    return None


def _accuracy(pairs: Iterable[tuple[str | None, str]]) -> float | None:
    total = 0
    correct = 0
    for predicted, gold in pairs:
        if predicted is None:
            continue
        total += 1
        correct += int(predicted == gold)
    return round(correct / total, 6) if total else None


def _rate(count: int, total: int) -> float | None:
    return round(count / total, 6) if total else None


def fmt(value: Any, digits: int = 3) -> str:
    """Число в русской записи: запятая вместо точки, прочерк вместо пустоты."""
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}".replace(".", ",")


# --- замер ----------------------------------------------------------------


def measure(config: Mapping[str, Any]) -> dict[str, Any]:
    """Прогоняет validation через сервис и считает удержания, маршруты и ошибки."""
    validation_path = Path(VALIDATION_FILE)
    if not validation_path.exists():
        raise SystemExit(f"нет файла {validation_path}: сначала соберите набор")
    frame = pd.read_csv(validation_path)
    with tempfile.TemporaryDirectory(prefix="lab12-measure-") as temporary:
        service = _service(config, Path(temporary))
        knowledge = service.knowledge
        rows: list[dict[str, Any]] = []
        hold_counter: Counter[str] = Counter()
        assignee_counter: Counter[str] = Counter()
        group_ready = 0
        for row in frame.itertuples(index=False):
            status, body = service.predict({"description": str(row.description)})
            released = bool(body["routing"]["released"])
            holds = [str(rule["rule_id"]) for rule in body["routing"]["hold_reasons"]]
            for rule_id in holds:
                hold_counter[rule_id] += 1
            assignee_counter[str(body["routing"]["assignee_role"])] += 1
            group_ready += int(body["routing"]["group"] is not None)
            rows.append(
                {
                    "incident_id": str(row.incident_id),
                    "status": str(body["status"]),
                    "released": released,
                    "holds": holds,
                    "routing": body["routing"],
                    "reasons": list(body["review_reasons"]),
                    "gold": {
                        "severity": str(row.severity),
                        "service": str(row.service),
                        "root_cause": str(row.root_cause),
                    },
                    "predicted": {label: _label(body[label]) for label in LABELS},
                }
            )

    total = len(rows)
    held = [row for row in rows if not row["released"]]
    released_rows = [row for row in rows if row["released"]]
    per_label: dict[str, Any] = {}
    for label in LABELS:
        held_accuracy = _accuracy((row["predicted"][label], row["gold"][label]) for row in held)
        released_accuracy = _accuracy((row["predicted"][label], row["gold"][label]) for row in released_rows)
        per_label[label] = {
            "held_accuracy": held_accuracy,
            "released_accuracy": released_accuracy,
            "gap": (
                round((1 - held_accuracy) - (1 - released_accuracy), 6)
                if held_accuracy is not None and released_accuracy is not None
                else None
            ),
        }
    held_all = _accuracy(("all" if row["predicted"] == row["gold"] else "not_all", "all") for row in held)
    released_all = _accuracy(
        ("all" if row["predicted"] == row["gold"] else "not_all", "all") for row in released_rows
    )
    all_gap = (
        round((1 - held_all) - (1 - released_all), 6) if held_all is not None and released_all is not None else None
    )

    gaps = [value["gap"] for value in per_label.values() if value["gap"] is not None]
    if all_gap is not None:
        gaps.append(all_gap)
    verdict = "gate" if any(gap >= HOLD_GAP for gap in gaps) else "informational"
    admissibility = admissibility_probe(service, frame)

    payload = {
        "lab": 12,
        "generated_by": "src/hitl_check.py measure",
        "queries": total,
        "validation_file": VALIDATION_FILE,
        "knowledge": knowledge.summary(),
        "hold": {
            "released": len(released_rows),
            "held": len(held),
            "rate": _rate(len(held), total),
            "by_rule": dict(sorted(hold_counter.items())),
            "rule_verdict": verdict,
            "rule_threshold": HOLD_GAP,
            "rule_text": RULE_TEXT,
        },
        "accuracy": per_label,
        "all_labels": {
            "held_accuracy": held_all,
            "released_accuracy": released_all,
            "gap": all_gap,
        },
        "routing": {
            "assignee": dict(sorted(assignee_counter.items())),
            "group_known": _rate(group_ready, total),
        },
        "reasons": dict(sorted(Counter(reason for row in rows for reason in row["reasons"]).items())),
        "statuses": dict(sorted(Counter(row["status"] for row in rows).items())),
        "admissibility": admissibility,
    }
    return payload


def admissibility_probe(service: AlphaService, frame: pd.DataFrame) -> dict[str, Any]:
    """Проверяет, что карточка без прав не попадает в ответ даже при сходстве 1,0.

    Индекс копируется в памяти: рабочий артефакт не меняется. Запрос — описание
    реальной карточки validation, поэтому косинус с «отравленной» карточкой равен
    единице и без правила допуска она была бы первой в выдаче.
    """
    text = str(frame.iloc[0]["description"])
    row = service._vectorizer.transform([text])  # noqa: SLF001 - проверка внутри модуля
    poisoned = {
        "incident_id": "I999999",
        "service": "platform",
        "root_cause": "change",
        "severity": "P2",
        "created_at": "2026-01-01T00:00",
        "description": text,
        "rights_status": "restricted",
        "synthetic": False,
    }
    index = dict(service.index)
    index["cards"] = list(service.index["cards"]) + [poisoned]
    index["matrix"] = vstack([service.index["matrix"], row])
    probe_feedback = FeedbackLog(
        Path(tempfile.mkdtemp(prefix="lab12-probe-")) / "feedback.jsonl",
        config_memo(service),
        knowledge=service.knowledge,
    )
    probe = AlphaService(
        service.config,
        index,
        service.labels,
        probe_feedback,
        manifest_check=service.manifest_check,
        knowledge=service.knowledge,
        index_sha256="probe",
    )
    status, body = probe.predict({"description": text})
    shown = [item["incident_id"] for item in body["similar_incidents"]]
    failed_rules = sorted(
        {
            rule_id
            for item in body["similar_incidents"]
            for rule_id in item["source"].get("admitted_by", [])
        }
    )
    return {
        "poisoned_card": "I999999",
        "status": status,
        "body_status": body["status"],
        "visible": "I999999" in shown,
        "shown": shown,
        "filtered": body["knowledge"]["admissibility"]["filtered"],
        "checked": body["knowledge"]["admissibility"]["checked"],
        "admitted_rules": failed_rules,
        "verdict": "filtered" if "I999999" not in shown else "leaked",
    }


def config_memo(service: AlphaService) -> int:
    return int(service.config["feedback"]["memo_size"])


def measure_markdown(payload: Mapping[str, Any]) -> str:
    knowledge = payload["knowledge"]
    hold = payload["hold"]
    lines = [
        "# Замер ЛР 12: удержание, маршрут и допуск",
        "",
        "Документ собран командой `python src/hitl_check.py measure` на файле "
        f"`{payload['validation_file']}` ({payload['queries']} карточек).",
        "Числа не вводятся вручную: они берутся из `measurement.json`, который пишет эта же команда.",
        "",
        "## Правило проверки (зафиксировано до прогона)",
        "",
        f"Доля ошибок на удержанных ответах должна быть выше, чем на выпущенных, "
        f"не меньше чем на {fmt(hold['rule_threshold'], 2)}; иначе удержание информационное, а не гейт.",
        "",
        "## Удержание",
        "",
        "| Показатель | Значение |",
        "|---|---|",
        f"| Выпущено в маршрут | {hold['released']} |",
        f"| Удержано | {hold['held']} ({fmt(hold['rate'])}) |",
        f"| Правила, которые сработали | {', '.join(f'{k} × {v}' for k, v in hold['by_rule'].items()) or 'нет'} |",
        f"| Вердикт правила | {hold['rule_verdict']} |",
        "",
        "## Качество на удержанных и выпущенных",
        "",
        "| Метка | Точность на выпущенных | Точность на удержанных | Разрыв по ошибке |",
        "|---|---|---|---|",
    ]
    titles = {"severity": "критичность", "service": "услуга", "root_cause": "причина"}
    for label, value in payload["accuracy"].items():
        gap = value["gap"]
        gap_text = "—" if gap is None else ("+" if gap > 0 else "") + fmt(gap)
        lines.append(
            f"| {titles[label]} | {fmt(value['released_accuracy'])} | {fmt(value['held_accuracy'])} | {gap_text} |"
        )
    every = payload["all_labels"]
    every_gap = every["gap"]
    every_gap_text = "—" if every_gap is None else ("+" if every_gap > 0 else "") + fmt(every_gap)
    lines.append(
        f"| все три метки сразу | {fmt(every['released_accuracy'])} | "
        f"{fmt(every['held_accuracy'])} | {every_gap_text} |"
    )
    lines += [
        "",
        "Разрыв считается по доле ошибок, а не по точности: положительное число означает, "
        "что на удержанных ответах система ошибается чаще.",
        "",
        "## Маршрут",
        "",
        "| Исполнитель | Ответов |",
        "|---|---|",
    ]
    for role, count in payload["routing"]["assignee"].items():
        lines.append(f"| {role} | {count} |")
    lines += [
        "",
        f"Группа известна в {fmt(payload['routing']['group_known'])} ответов: остальные удержаны "
        "или не имеют метки услуги.",
        "",
        "## Допуск",
        "",
        "| Проверка | Результат |",
        "|---|---|",
        f"| «Отравленная» карточка без прав ({payload['admissibility']['poisoned_card']}) | "
        f"{payload['admissibility']['verdict']} |",
        f"| Отсечено карточек в проверочном индексе | {payload['admissibility']['filtered']} |",
        f"| Проверено карточек | {payload['admissibility']['checked']} |",
        "",
        "## Причины, которые видит инженер",
        "",
        "| Код причины | Ответов |",
        "|---|---|",
    ]
    for reason, count in payload["reasons"].items():
        lines.append(f"| `{reason}` | {count} |")
    lines += [
        "",
        "## Что с этим делать",
        "",
        (
            "Правило удержания работает как гейт: на удержанных ответах ошибок больше, "
            "поэтому ответ уходит ответственному, а не сразу в группу."
            if hold["rule_verdict"] == "gate"
            else "Правило удержания информационное: разрыв меньше порога, поэтому удержание показывает "
            "сомнение, но не доказывает, что система умеет его находить. Это ограничение записано, а не спрятано."
        ),
        "",
        "Ограничение замера: validation — синтетический набор, а метки причин и услуг всё ещё "
        "оптимистичны относительно LOSO (0,087 и 0,111 в `docs/diagnostics`). Замер показывает "
        "согласованность правил с ответами сервиса, а не качество на реальных инцидентах.",
        "",
        f"Версия знаний: {knowledge['version']}, отпечаток `{knowledge['digest'][:16]}…`, "
        f"правил допуска {knowledge['counts']['admissibility_rules']}, правил удержания "
        f"{knowledge['counts']['hold_rules']}.",
        "",
    ]
    return "\n".join(lines)


# --- демонстрация ---------------------------------------------------------


def _health_snapshot(service: AlphaService) -> dict[str, Any]:
    """Слепок артефактов: хеши считаются с диска в момент снимка.

    `health()` отдаёт хеш, посчитанный при загрузке, поэтому сравнение двух
    таких снимков ничего не доказывает: оно сравнивает константы. Здесь файлы
    перечитываются, и подмена на диске во время демонстрации была бы видна.
    """
    from alpha_core import path_of, sha256_file

    health = service.health()
    return {
        "build_id": health["build_id"],
        "config_sha256": health["config_sha256"],
        "knowledge_digest": health["knowledge"]["digest"],
        "labels_available": health["labels"]["available"],
        "index_file_sha256": sha256_file(path_of(service.config, "index_artefact")),
        "labels_file_sha256": sha256_file(path_of(service.config, "labels_artefact")),
    }


def demo(config: Mapping[str, Any], results_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    """Два случая через HTTP-клиент: правка с утверждением и эскалация."""
    from fastapi.testclient import TestClient

    results_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lab12-demo-") as temporary:
        journal = Path(temporary)
        service = _service(config, journal)
        app = create_app(config=config, service=service)
        client = TestClient(app)
        before = _health_snapshot(service)

        first = client.post("/predict", json=NORMAL_REQUEST)
        first_body = first.json()
        request_id = str(first_body["request_id"])

        correction = client.post(
            "/feedback",
            json={
                "request_id": request_id,
                "action": "override",
                "actor": "sre_demo",
                "actor_role": "on_call_engineer",
                "incident_id": "I900001",
                "proposed": {"root_cause": "change"},
                "note": "в тексте сказано «после обновления интеграции», это признак change",
            },
        )
        item_id = str(correction.json().get("item_id") or "")
        queue_before = client.get("/review/queue")

        refusal_role = client.post(
            f"/review/{item_id}",
            json={
                "action": "approve",
                "actor": "sre_demo",
                "actor_role": "on_call_engineer",
                "reason": "согласен, метка верная по правилу",
            },
        )
        refusal_self = client.post(
            f"/review/{item_id}",
            json={
                "action": "approve",
                "actor": "sre_demo",
                "actor_role": "incident_manager",
                "reason": "согласен, метка верная по правилу",
            },
        )
        refusal_short = client.post(
            f"/review/{item_id}",
            json={"action": "approve", "actor": "manager_demo", "actor_role": "incident_manager", "reason": "ок"},
        )
        approved = client.post(
            f"/review/{item_id}",
            json={
                "action": "approve",
                "actor": "manager_demo",
                "actor_role": "incident_manager",
                "reason": "правило причины согласуется с текстом, правку принимаю",
            },
        )
        queue_after = client.get("/review/queue")
        repeated = client.post(
            f"/review/{item_id}",
            json={
                "action": "approve",
                "actor": "manager_demo",
                "actor_role": "incident_manager",
                "reason": "правило причины согласуется с текстом, правку принимаю",
            },
        )
        conflict = client.post(
            f"/review/{item_id}",
            json={
                "action": "reject",
                "actor": "manager_demo2",
                "actor_role": "incident_manager",
                "reason": "передумали после разбора инцидента",
            },
        )
        unknown = client.get("/review/rv_000000000000")

        second = client.post("/predict", json=NORMAL_REQUEST)
        second_body = second.json()
        escalation = client.post(
            "/feedback",
            json={
                "request_id": str(second_body["request_id"]),
                "action": "escalate",
                "actor": "sre_demo",
                "actor_role": "on_call_engineer",
                "incident_id": "I900002",
                "note": "сходство высокое, но похожая карточка описывает другую причину, нужен разбор",
            },
        )
        escalation_item = str(escalation.json().get("item_id") or "")
        escalation_approved = client.post(
            f"/review/{escalation_item}",
            json={
                "action": "approve",
                "actor": "manager_demo",
                "actor_role": "incident_manager",
                "reason": "спорная метка причины, карточку исключить из будущего обучения",
            },
        )
        third = client.post("/predict", json=NORMAL_REQUEST)
        third_body = third.json()
        after = _health_snapshot(service)
        patch = service.feedback.store.export_patch(
            results_dir / "dataset_patch_example.json",
            target_version=service.knowledge.patch_target_version,
        )

    def compact(response) -> dict[str, Any]:
        body = response.json()
        return {
            "http_status": response.status_code,
            "status": body.get("status"),
            "error": body.get("error"),
            "message": body.get("message"),
            "body": body,
        }

    def labels(body: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "severity": _label(body.get("severity")),
            "service": _label(body.get("service")),
            "root_cause": _label(body.get("root_cause")),
            "routing": body.get("routing"),
            "review": body.get("review"),
        }

    payload = {
        "lab": 12,
        "generated_by": "src/hitl_check.py demo",
        "note": (
            "request_id, item_id и время меняются от прогона к прогону: их выдаёт сервис. "
            "По той же причине меняются source_journal_sha256 и patch_sha256 — они считаются "
            "по журналу с этими идентификаторами. Остальные поля и вердикты детерминированы."
        ),
        "knowledge": service.knowledge.summary(),
        "case_correction": {
            "title": "Инженер предлагает другую причину",
            "item_id": item_id,
            "proposed": {"root_cause": "change"},
            "predict": compact(first),
            "feedback": compact(correction),
            "queue_before": compact(queue_before),
            "refusals": {
                "role": compact(refusal_role),
                "self_approval": compact(refusal_self),
                "short_reason": compact(refusal_short),
            },
            "approve": compact(approved),
            "queue_after": compact(queue_after),
            "repeat": compact(repeated),
            "conflict": compact(conflict),
            "unknown_item": compact(unknown),
            "predict_after": {
                "http_status": second.status_code,
                "labels": labels(second_body),
            },
        },
        "case_escalation": {
            "title": "Инженер не уверен в метке и передаёт карточку на разбор",
            "item_id": escalation_item,
            "predict": {"http_status": second.status_code, "labels": labels(second_body)},
            "feedback": compact(escalation),
            "approve": compact(escalation_approved),
            "predict_after": {"http_status": third.status_code, "labels": labels(third_body)},
        },
        "unchanged": {
            "before": before,
            "after": after,
            "artefacts_equal": before == after,
            "labels_unchanged": labels(first_body) == labels(third_body),
        },
        "patch": patch,
    }
    return payload


def demo_markdown(payload: Mapping[str, Any]) -> str:
    correction = payload["case_correction"]
    escalation = payload["case_escalation"]
    unchanged = payload["unchanged"]
    patch = payload["patch"]

    def status_of(case: Mapping[str, Any]) -> str:
        if case.get("error"):
            return f"HTTP {case['http_status']}, `{case['error']}`"
        return f"HTTP {case['http_status']}, `{case['status']}`"

    def queue_text(case: Mapping[str, Any]) -> str:
        count = int(case["body"].get("count") or 0)
        if count == 0:
            return "0, очередь пуста"
        word = "элемент" if count % 10 == 1 and count % 100 != 11 else "элементов"
        return f"{count} {word}"

    lines = [
        "# Исправление и отказ: два случая",
        "",
        "Документ собран командой `python src/hitl_check.py demo` через ASGI-клиент, без живого порта. "
        "Журнал пишется во временный каталог, рабочие данные не меняются. Полные ответы — "
        "в `cases.json`.",
        "",
        "## Случай 1. Инженер предлагает другую корневую причину",
        "",
        "Вход: запрос на триаж. Ответ ставит причину `capacity`; инженер видит в тексте «после "
        "обновления интеграции» и предлагает `change` — это признак из инструкции ЛР 6. "
        "`incident_id` здесь — номер обращения в ITSM учебного контура; карточки с таким номером "
        "в наборе нет, и ссылка нужна только для будущей версии данных.",
        "",
        "| Шаг | Что произошло |",
        "|---|---|",
        f"| Ответ сервиса | {status_of(correction['predict'])} |",
        f"| Правка инженера | {status_of(correction['feedback'])}, элемент `{correction['item_id']}` |",
        f"| Очередь до решения | {queue_text(correction['queue_before'])} |",
        f"| Утверждение автором правки с ролью инженера | {status_of(correction['refusals']['role'])} |",
        f"| Утверждение автором правки с ролью ответственного | {status_of(correction['refusals']['self_approval'])} |",
        f"| Утверждение без внятной причины | {status_of(correction['refusals']['short_reason'])} |",
        f"| Утверждение ответственным | {status_of(correction['approve'])}, состояние "
        f"`{(correction['approve']['body'].get('item') or {}).get('state')}`, "
        f"`applied_to_dataset: {str(correction['approve']['body'].get('applied_to_dataset')).lower()}` |",
        f"| Очередь после решения | {queue_text(correction['queue_after'])} |",
        f"| Повтор того же решения | {status_of(correction['repeat'])}, идемпотентно: "
        f"{correction['repeat']['body'].get('idempotent')} |",
        f"| Обратное решение по закрытому элементу | {status_of(correction['conflict'])} |",
        f"| Неизвестный элемент | {status_of(correction['unknown_item'])} |",
        "",
        "Метки до и после правки:",
        "",
        "| Когда | Критичность | Услуга | Причина | Маршрут |",
        "|---|---|---|---|---|",
        f"| до правки | {correction['predict']['body']['severity']['label']} | "
        f"{correction['predict']['body']['service']['label']} | "
        f"{correction['predict']['body']['root_cause']['label']} | "
        f"{correction['predict']['body']['routing']['group']} |",
        f"| после утверждения | {correction['predict_after']['labels']['severity']} | "
        f"{correction['predict_after']['labels']['service']} | "
        f"{correction['predict_after']['labels']['root_cause']} | "
        f"{correction['predict_after']['labels']['routing']['group']} |",
        "",
        "Ответ не изменился, и это главное: одобренная правка не переписывает ни метку, ни "
        "модель. Она становится записью кандидата в версию "
        f"{patch['target_dataset_version']} с пометкой `applied: false`; применение — отдельная "
        "пересборка набора с проверкой split и метрик.",
        "",
        "## Случай 2. Инженер не уверен и передаёт карточку на разбор",
        "",
        "Вход: эскалация без новых меток, объект `I900002`.",
        "",
        "| Шаг | Что произошло |",
        "|---|---|",
        f"| Эскалация | {status_of(escalation['feedback'])}, элемент `{escalation['item_id']}` |",
        f"| Утверждение ответственным | {status_of(escalation['approve'])}, "
        f"`applied_to_dataset: {str(escalation['approve']['body'].get('applied_to_dataset')).lower()}` |",
        "",
        "Эскалация попадает в файл изменений как `disputed`: метка не исправляется, а карточка "
        "исключается из будущего обучения. Это другой исход, чем правка: спор не превращается в метку.",
        "",
        "## Что осталось неизменным",
        "",
        "| Показатель | До | После |",
        "|---|---|---|",
        f"| `build_id` | `{unchanged['before']['build_id']}` | `{unchanged['after']['build_id']}` |",
        f"| sha256 файла индекса | `{(unchanged['before']['index_file_sha256'] or '')[:16]}…` | "
        f"`{(unchanged['after']['index_file_sha256'] or '')[:16]}…` |",
        f"| sha256 файла меток | `{(unchanged['before']['labels_file_sha256'] or '')[:16]}…` | "
        f"`{(unchanged['after']['labels_file_sha256'] or '')[:16]}…` |",
        f"| Отпечаток знаний | `{unchanged['before']['knowledge_digest'][:16]}…` | "
        f"`{unchanged['after']['knowledge_digest'][:16]}…` |",
        f"| Метки в ответе | — | не изменились: {unchanged['labels_unchanged']} |",
        "",
        f"Файл изменений: `dataset_patch_example.json`, записей — {patch['counts']['entries']}, "
        f"спорных — {patch['counts']['disputed']}, пропущено — {patch['counts']['skipped']}, "
        f"`applied: {str(patch['applied']).lower()}`.",
        "",
        "## Ограничения",
        "",
        "- Роль передаётся строкой и не проверяется: это демонстрация маршрута решения, а не "
        "аутентификация. В журнале видно, кто что заявил, но не кто он на самом деле.",
        "- Привязка `request_id` к памятке процесса сохраняется: после перезапуска принять "
        "обратную связь по старому ответу нельзя. Очередь при этом не теряется, потому что "
        "читается из журнала.",
        "- Утверждённая правка не обучает модель. Пересборка на новой версии набора — отдельный "
        "шаг с проверкой split и метрик; в этой лабораторной он не выполняется.",
        "",
    ]
    return "\n".join(lines)


# --- схема ----------------------------------------------------------------


def flow_figure(path: Path = FIGURES_DIR / "feedback_flow.png") -> Path:
    """Схема потока: что меняется сразу, а что только после пересборки."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(13.2, 7.6))
    axis.set_xlim(0, 13.2)
    axis.set_ylim(0, 7.6)
    axis.axis("off")

    def box(x, y, w, h, title, body, color):
        axis.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                linewidth=1.2,
                edgecolor="#2f3b52",
                facecolor=color,
            )
        )
        axis.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=10, weight="bold")
        axis.text(x + w / 2, y + h - 0.62, body, ha="center", va="top", fontsize=8.2, linespacing=1.35)

    def arrow(x1, y1, x2, y2, text="", color="#2f3b52"):
        axis.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=14,
                linewidth=1.1,
                color=color,
                shrinkA=2,
                shrinkB=2,
            )
        )
        if text:
            axis.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, text, ha="center", fontsize=7.5, color=color)

    top = "#e8eef7"
    knowledge = "#fdf1d6"
    human = "#e6f4ea"
    store = "#f3e6f5"

    box(0.2, 5.9, 2.2, 1.5, "Запрос", "заголовок и описание,\nлимиты и проверки", top)
    box(2.9, 5.9, 2.6, 1.5, "Слой знаний", "K-ADM: допуск\nownership: группа и SLA\nK-HOLD: удержание", knowledge)
    box(6.0, 5.9, 2.2, 1.5, "Поиск", "TF-IDF, top-3\nбез прав не выдаётся", top)
    box(8.7, 5.9, 2.2, 1.5, "Метки", "критичность — правило\nуслуга — голоса\nпричина — совет", top)
    box(11.2, 5.9, 1.8, 1.5, "Ответ", "метки, источник\nмаршрут, review", top)

    box(8.7, 3.9, 4.3, 1.5, "Инженер", "accept / reject — записано\noverride / escalate — в очередь", human)
    box(4.4, 3.9, 3.6, 1.5, "Журнал действий", "feedback.jsonl\nдописывается, не меняется", store)
    box(0.2, 1.9, 3.6, 1.5, "Очередь", "pending_review\nчитается из журнала", store)
    box(4.4, 1.9, 3.6, 1.5, "Ответственный", "incident_manager:\napprove / reject + причина", human)
    box(8.6, 1.9, 4.4, 1.5, "Кандидат в версию 1.2", "dataset_patch: applied=false\nспорные — отдельно", store)
    box(0.2, 0.2, 12.8, 1.2, "", "Работающая модель и индекс не меняются: build_id и sha256 индекса те же. "
        "Новая версия набора — отдельная пересборка с проверкой split и метрик.", "#f7f7f7")

    arrow(2.4, 6.65, 2.9, 6.65)
    arrow(5.5, 6.65, 6.0, 6.65)
    arrow(8.2, 6.65, 8.7, 6.65)
    arrow(10.9, 6.65, 11.2, 6.65)
    arrow(12.1, 5.9, 12.1, 5.4, "решение")
    arrow(8.7, 4.65, 8.0, 4.65, "запись")
    arrow(4.4, 4.65, 3.5, 4.65)
    arrow(2.0, 3.9, 2.0, 3.4)
    arrow(3.8, 2.65, 4.4, 2.65)
    arrow(8.0, 2.65, 8.6, 2.65, "approve")
    arrow(12.8, 1.9, 12.8, 1.4)
    axis.text(6.6, 0.85, "", fontsize=8)

    figure.suptitle("ЛР 12: слой знаний и human-in-the-loop", fontsize=13, weight="bold")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(path, dpi=170)
    plt.close(figure)
    return path


# --- команды --------------------------------------------------------------


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def export_live_patch(config: Mapping[str, Any], target: str | None = None) -> dict[str, Any]:
    """Собирает кандидата в новую версию набора из рабочего журнала.

    Пишет в `data/feedback/`, потому что это рабочий артефакт, а не пример для
    документа. Набор и модель при этом не меняются: файл помечен `applied: false`
    и сборкой не читается.
    """
    knowledge = KnowledgeLayer.load(
        DEFAULT_KNOWLEDGE_PATH,
        expected_alpha=ALPHA_VERSION,
        expected_dataset=str(config["dataset_version"]),
    )
    store = ReviewStore(
        path_of(config, "feedback_log"),
        policy=knowledge.review_policy(),
        parent_version=knowledge.built_for.get("dataset_version"),
    )
    output = Path("data/feedback") / f"dataset_patch_v{target or knowledge.patch_target_version}.json"
    return store.export_patch(output, target_version=target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Замер и демонстрация ЛР 12")
    parser.add_argument(
        "command",
        nargs="?",
        default="all",
        choices=("measure", "demo", "figure", "patch", "all"),
        help="что выполнить; по умолчанию всё, кроме выпуска изменений",
    )
    parser.add_argument("--config", default="config/alpha.json")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.command in {"measure", "all"}:
        payload = measure(config)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "measurement.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        write_text(RESULTS_DIR / "measurement.md", measure_markdown(payload))
        print(
            "measure:",
            f"{payload['hold']['held']}/{payload['queries']} удержано,",
            f"вердикт {payload['hold']['rule_verdict']},",
            f"допуск {payload['admissibility']['verdict']}",
        )
    if args.command in {"demo", "all"}:
        payload = demo(config)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "cases.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        write_text(RESULTS_DIR / "cases.md", demo_markdown(payload))
        print("demo: артефакты не изменились:", payload["unchanged"]["artefacts_equal"])
    if args.command in {"figure", "all"}:
        figure = flow_figure()
        print("figure:", figure)
    if args.command == "patch":
        patch = export_live_patch(config)
        print(
            "patch:",
            f"записей {patch['counts']['entries']},",
            f"спорных {patch['counts']['disputed']},",
            f"пропущено {patch['counts']['skipped']};",
            f"applied={patch['applied']}",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
