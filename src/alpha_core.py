"""Ядро alpha 1.0: артефакт, загрузка, прогноз без HTTP.

Модуль отделён от HTTP-слоя, чтобы контракт можно было проверить без сервера:
`AlphaService.predict` принимает уже разобранный запрос и возвращает пару
«HTTP-код, тело ответа». Так тесты не зависят от FastAPI, а сервер остаётся
тонкой обёрткой.

Сборка артефакта:

* читается только train, карточки с `rights_status = demo_allowed` и
  `synthetic = true` (в наборе 1.1 проходят все 3 600);
* словарь и IDF считаются только по train и сверяются с манифестом ЛР 6;
* критичность ставит правило по таблице последствий, услугу — голосование по
  трём ближайшим карточкам, причину — логистическая регрессия.

Модель на запросе не обучается: артефакт собирается командой `build` и
загружается один раз.

Запуск из корня репозитория:
    python src/alpha_api.py build
    python src/alpha_api.py predict --json '{"description": "..."}'
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from incident_taxonomy import IMPACT_SEVERITY, ROOT_CAUSES, SCENARIOS, SERVICES, SEVERITIES
from prepare_features import fit_vectorizer, vocabulary_hash
from text_utils import normalise

ALPHA_VERSION = "1.0"
CORE_VERSION = "1.0"
DATASET_VERSION = "1.1"

# Версии частей артефакта попадают в ответ: по ним видно, чем получена метка.
MODEL_VERSIONS = {
    "alpha": ALPHA_VERSION,
    "vectorizer": "1.0",
    "cause_classifier": "1.0",
    "severity_classifier": "1.0",
    "impact_table": "1.1",
    "dataset": DATASET_VERSION,
    "prompt_template": None,
}

# Параметры совпадают с переранжировщиком ЛР 9 и классификаторами ЛР 10: это та
# же модель, а не новая, иначе опубликованное качество к ней не относится.
CLASSIFIER_PARAMS = {
    "solver": "lbfgs",
    "C": 1.0,
    "max_iter": 2000,
    "class_weight": "balanced",
}

CARD_COLUMNS = (
    "incident_id",
    "service",
    "root_cause",
    "severity",
    "created_at",
    "description",
    "rights_status",
    "synthetic",
)
CATALOGUE_POLICY = "demo_allowed_only"
DECISIONS = ("accept", "override", "reject")
MAX_NOTE_CHARS = 500

DISCLAIMER = (
    "score — косинусное сходство TF-IDF, а не вероятность правильной метки и не "
    "подтверждение прав на текст; метка носит рекомендательный характер, решение "
    "принимает инженер"
)

CONFIG_SECTIONS = {
    "config_version",
    "alpha_version",
    "dataset_version",
    "model",
    "paths",
    "limits",
    "review",
    "feedback",
    "server",
    "secrets",
}
PATH_KEYS = (
    "train_csv",
    "manifest",
    "index_artefact",
    "labels_artefact",
    "feedback_log",
    "build_report",
    "report_dir",
)


class AlphaError(Exception):
    """Ошибка контракта: код, сообщение и HTTP-статус едут вместе."""

    def __init__(self, code: str, message: str, http_status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = int(http_status)

    def payload(self) -> dict[str, Any]:
        return {"status": "error", "error": self.code, "message": self.message}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_joblib(payload: Any, path: Path) -> None:
    """Пишет артефакт через временный файл: прерывание не оставит половину."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    joblib.dump(payload, temporary)
    os.replace(temporary, path)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


# --- конфигурация ---------------------------------------------------------


def _require_int(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AlphaError("config_invalid", f"{name}: нужно целое число", 500)
    if value < minimum:
        raise AlphaError("config_invalid", f"{name}: значение меньше {minimum}", 500)
    return value


def _require_number(value: Any, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AlphaError("config_invalid", f"{name}: нужно число", 500)
    if not low <= float(value) <= high:
        raise AlphaError("config_invalid", f"{name}: значение вне [{low}, {high}]", 500)
    return float(value)


def load_config(path: str | Path = "config/alpha.json") -> dict[str, Any]:
    """Читает и проверяет конфигурацию; неизвестные разделы считаются опечаткой."""
    config_path = Path(path)
    try:
        raw = config_path.read_bytes()
    except OSError as error:
        raise AlphaError("config_invalid", f"нет файла конфигурации {config_path}", 500) from error
    try:
        config = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AlphaError("config_invalid", f"конфигурация не разбирается как JSON: {error}", 500) from error
    if not isinstance(config, dict):
        raise AlphaError("config_invalid", "конфигурация должна быть JSON-объектом", 500)

    unknown = sorted(set(config) - CONFIG_SECTIONS)
    if unknown:
        raise AlphaError("config_invalid", f"неизвестные разделы конфигурации: {unknown}", 500)
    missing = sorted(CONFIG_SECTIONS - set(config))
    if missing:
        raise AlphaError("config_invalid", f"нет разделов конфигурации: {missing}", 500)
    if str(config["alpha_version"]) != ALPHA_VERSION:
        raise AlphaError(
            "config_invalid",
            f"alpha_version {config['alpha_version']} не совпадает с кодом {ALPHA_VERSION}",
            500,
        )
    if str(config["dataset_version"]) != DATASET_VERSION:
        raise AlphaError(
            "config_invalid",
            f"dataset_version {config['dataset_version']} не совпадает с артефактом {DATASET_VERSION}",
            500,
        )
    if not isinstance(config["model"], dict) or not config["model"].get("name"):
        raise AlphaError("config_invalid", "model: нужно имя модели", 500)

    paths = config["paths"]
    if not isinstance(paths, dict) or sorted(paths) != sorted(PATH_KEYS):
        raise AlphaError(
            "config_invalid",
            f"в paths должны быть ровно ключи {list(PATH_KEYS)}",
            500,
        )
    for key, value in paths.items():
        if not isinstance(value, str) or not value:
            raise AlphaError("config_invalid", f"paths.{key}: нужна непустая строка", 500)
    secrets_block = config["secrets"]
    if not isinstance(secrets_block, dict) or set(secrets_block) - {"note"}:
        raise AlphaError(
            "config_invalid",
            "secrets: допускается только пояснение note, значения ключей хранятся вне репозитория",
            500,
        )
    if find_secret_like(json.dumps(config, ensure_ascii=False)):
        raise AlphaError("config_invalid", "в конфигурации найдено похожее на секрет значение", 500)

    limits = config["limits"]
    if not isinstance(limits, dict):
        raise AlphaError("config_invalid", "limits: нужен объект", 500)
    for name, minimum in (
        ("top_k", 1),
        ("max_query_chars", 100),
        ("min_query_words", 1),
        ("max_body_bytes", 1024),
        ("max_excerpt_chars", 20),
        ("max_title_chars", 1),
    ):
        _require_int(limits.get(name), f"limits.{name}", minimum)
    if limits["min_query_words"] > limits["max_query_chars"]:
        raise AlphaError("config_invalid", "min_query_words больше max_query_chars", 500)

    review = config["review"]
    if not isinstance(review, dict) or set(review) != {"service_support_threshold"}:
        raise AlphaError("config_invalid", "review: нужен только service_support_threshold", 500)
    _require_number(review["service_support_threshold"], "review.service_support_threshold", 0.0, 1.0)

    feedback = config["feedback"]
    if not isinstance(feedback, dict) or set(feedback) != {"memo_size"}:
        raise AlphaError("config_invalid", "feedback: нужен только memo_size", 500)
    _require_int(feedback["memo_size"], "feedback.memo_size", 1)

    server = config["server"]
    if not isinstance(server, dict) or set(server) != {"host", "port"}:
        raise AlphaError("config_invalid", "server: нужны host и port", 500)
    if not isinstance(server["host"], str) or not server["host"]:
        raise AlphaError("config_invalid", "server.host: нужна непустая строка", 500)
    _require_int(server["port"], "server.port", 1)
    if server["port"] > 65535:
        raise AlphaError("config_invalid", "server.port больше 65535", 500)

    config["config_sha256"] = sha256_bytes(raw)
    config["config_path"] = str(config_path)
    return config


def path_of(config: Mapping[str, Any], key: str) -> Path:
    return Path(str(config["paths"][key]))


# --- таблица последствий --------------------------------------------------


def impact_table() -> list[tuple[str, str]]:
    """Пары «фраза последствия → критичность» из опубликованной таксономии.

    Таблица повторяет правило ЛР 10: фразы берутся из сценариев, критичность —
    из `IMPACT_SEVERITY` по тому же индексу. Расхождение длины — ошибка данных,
    а не повод молча пропустить фразу.
    """
    pairs: list[tuple[str, str]] = []
    for scenario in SCENARIOS:
        severities = IMPACT_SEVERITY.get(scenario["id"], {})
        phrases = scenario.get("impacts_ru", ())
        values = severities.get("ru", ())
        if len(phrases) != len(values):
            raise AlphaError(
                "taxonomy_invalid",
                f"{scenario['id']}: {len(phrases)} фраз и {len(values)} оценок",
                500,
            )
        for phrase, severity in zip(phrases, values):
            pairs.append((normalise(phrase), severity))
        impact_en = scenario.get("impact_en")
        if impact_en:
            if not severities.get("en"):
                raise AlphaError(
                    "taxonomy_invalid",
                    f"{scenario['id']}: английская фраза без критичности",
                    500,
                )
            pairs.append((normalise(impact_en), severities["en"]))
    unknown = sorted({severity for _, severity in pairs} - set(SEVERITIES))
    if unknown:
        raise AlphaError("taxonomy_invalid", f"критичность вне таксономии: {unknown}", 500)
    if not pairs:
        raise AlphaError("taxonomy_invalid", "таблица последствий пуста", 500)
    return sorted(pairs)


def match_impact(text: str, table: Sequence[tuple[str, str]]) -> str | None:
    """Критичность по самой длинной найденной фразе; None, если фразы нет."""
    lowered = normalise(text)
    best: tuple[str, str] | None = None
    for phrase, severity in table:
        if phrase and phrase in lowered and (best is None or len(phrase) > len(best[0])):
            best = (phrase, severity)
    return best[1] if best else None


# --- сборка артефакта -----------------------------------------------------


def select_catalogue(train: pd.DataFrame) -> pd.DataFrame:
    """Карточки, которые разрешено показывать: права и синтетика проверяются здесь."""
    missing = [column for column in CARD_COLUMNS if column not in train.columns]
    if missing:
        raise AlphaError("dataset_invalid", f"в train нет колонок: {missing}", 500)
    rights = train["rights_status"].astype(str).str.strip().str.lower()
    synthetic = train["synthetic"].astype(str).str.strip().str.lower()
    catalogue = train[(rights == "demo_allowed") & (synthetic == "true")].copy()
    if catalogue.empty:
        raise AlphaError("catalogue_empty", "ни одна карточка не прошла фильтр прав", 500)

    for column, allowed in (
        ("service", set(SERVICES)),
        ("root_cause", set(ROOT_CAUSES)),
        ("severity", set(SEVERITIES)),
    ):
        unknown = sorted(set(catalogue[column].astype(str)) - allowed)
        if unknown:
            raise AlphaError("dataset_invalid", f"{column}: значения вне таксономии {unknown}", 500)
    duplicates = catalogue["incident_id"].astype(str).duplicated()
    if duplicates.any():
        raise AlphaError("dataset_invalid", "в каталоге повторяются incident_id", 500)
    return catalogue.sort_values("incident_id").reset_index(drop=True)


def fit_label_models(matrix, catalogue: pd.DataFrame) -> dict[str, LogisticRegression]:
    models = {}
    for target in ("root_cause", "severity"):
        model = LogisticRegression(**CLASSIFIER_PARAMS)
        model.fit(matrix, catalogue[target].astype(str).to_numpy())
        models[target] = model
    return models


def check_manifest(vectorizer, manifest_path: Path | None) -> dict[str, Any]:
    """Сверяет словарь с манифестом ЛР 6; расхождение — другой эксперимент."""
    actual = vocabulary_hash(vectorizer)
    if manifest_path is None:
        return {"checked": False, "actual": actual, "note": "манифест не задан"}
    if not manifest_path.exists():
        raise AlphaError("manifest_missing", f"нет манифеста {manifest_path}", 503)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AlphaError("manifest_missing", f"манифест не читается: {error}", 503) from error
    if not isinstance(manifest, dict):
        raise AlphaError("manifest_missing", f"манифест должен быть JSON-объектом: {manifest_path}", 503)
    expected = manifest.get("vocabulary_sha256")
    block = {
        "checked": True,
        "path": str(manifest_path),
        "expected": expected,
        "actual": actual,
        "match": expected == actual,
    }
    if expected != actual:
        raise AlphaError(
            "vocabulary_mismatch",
            "словарь артефакта не совпал с манифестом ЛР 6: словарь пересобран без новой версии",
            503,
        )
    return block


def build_artefacts(
    train: pd.DataFrame,
    config: Mapping[str, Any],
    *,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Обучает модель на train и сохраняет два файла: индекс и метки.

    Индекс и метки разделены намеренно: без файла меток сервис отвечает
    `fallback` (есть top-3, нет меток), а без индекса — `503`. Это объявленные
    пути отказа из ЛР 10, и их можно проверить, не ломая рабочий артефакт.
    """
    catalogue = select_catalogue(train)
    vectorizer = fit_vectorizer(catalogue)
    matrix = vectorizer.transform(catalogue["description"].astype(str))
    manifest_block = check_manifest(vectorizer, manifest_path)
    models = fit_label_models(matrix, catalogue)
    table = impact_table()

    cards = catalogue[
        ["incident_id", "service", "root_cause", "severity", "created_at", "description"]
    ].to_dict("records")
    for card in cards:
        card["incident_id"] = str(card["incident_id"])
        card["service"] = str(card["service"])
        card["root_cause"] = str(card["root_cause"])
        card["severity"] = str(card["severity"])
        card["created_at"] = str(card["created_at"])
        card["description"] = str(card["description"])

    built_at = utc_now()
    versions = dict(MODEL_VERSIONS)
    versions["config"] = str(config["config_version"])
    # build_id детерминирован: одинаковые конфигурация, словарь и объём каталога
    # дают один и тот же идентификатор, а пересборка на других данных — новый.
    build_id = sha256_bytes(
        f"{config['config_sha256']}:{manifest_block['actual']}:{len(catalogue)}".encode("utf-8")
    )[:32]
    index_bundle = {
        "alpha_version": ALPHA_VERSION,
        "build_id": build_id,
        "built_at": built_at,
        "config_version": str(config["config_version"]),
        "config_sha256": str(config["config_sha256"]),
        "dataset_version": str(config["dataset_version"]),
        "model_versions": versions,
        "vectorizer": vectorizer,
        "matrix": matrix,
        "cards": cards,
        "vocabulary_sha256": manifest_block["actual"],
        "manifest": manifest_block,
    }
    labels_bundle = {
        "alpha_version": ALPHA_VERSION,
        "build_id": build_id,
        "built_at": built_at,
        "config_sha256": str(config["config_sha256"]),
        "model_versions": versions,
        "cause_model": models["root_cause"],
        "severity_model": models["severity"],
        "classes": {
            "root_cause": sorted(ROOT_CAUSES),
            "severity": sorted(SEVERITIES),
        },
    }

    index_path = path_of(config, "index_artefact")
    labels_path = path_of(config, "labels_artefact")
    _write_joblib(index_bundle, index_path)
    _write_joblib(labels_bundle, labels_path)

    report = {
        "alpha_version": ALPHA_VERSION,
        "core_version": CORE_VERSION,
        "build_id": build_id,
        "config_version": str(config["config_version"]),
        "config_sha256": str(config["config_sha256"]),
        "dataset_version": str(config["dataset_version"]),
        "built_at": built_at,
        "train_rows": int(len(train)),
        "catalogue_rows": int(len(catalogue)),
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "vocabulary_sha256": manifest_block["actual"],
        "manifest": manifest_block,
        "model_versions": versions,
        "classes": labels_bundle["classes"],
        "artefacts": {
            "index": {
                "path": str(index_path),
                "bytes": index_path.stat().st_size,
                "sha256": sha256_file(index_path),
            },
            "labels": {
                "path": str(labels_path),
                "bytes": labels_path.stat().st_size,
                "sha256": sha256_file(labels_path),
            },
        },
        "limits": dict(config["limits"]),
        "secrets": "секретов нет: внешних сервисов и ключей модуль не использует",
    }
    report_path = path_of(config, "build_report")
    try:
        _write_json(report_path, report)
    except OSError as error:
        raise AlphaError("report_unavailable", f"отчёт сборки не записывается: {error}", 500) from error
    return report


def build_from_config(config: Mapping[str, Any]) -> dict[str, Any]:
    train_path = path_of(config, "train_csv")
    try:
        train = pd.read_csv(train_path, dtype=str, keep_default_na=False)
    except OSError as error:
        raise AlphaError(
            "dataset_missing",
            f"нет файла {train_path}: сначала постройте набор командами пайплайна",
            500,
        ) from error
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise AlphaError("dataset_invalid", f"файл {train_path} пуст или битый: {error}", 500) from error
    manifest = path_of(config, "manifest")
    return build_artefacts(train, config, manifest_path=manifest)


# --- голосование и поиск --------------------------------------------------


def top_matches(scores: np.ndarray, cards: Sequence[Mapping[str, Any]], k: int) -> list[int]:
    """Индексы top-k по убыванию сходства; ничья решается по incident_id.

    Нулевые пары отбрасываются: карточка без общих слов не является
    совпадением. Сортировка детерминирована, иначе два одинаковых запроса
    возвращали бы разный порядок.
    """
    if scores.size == 0 or k <= 0:
        return []
    limit = min(int(k), int(scores.size))
    candidates = np.argsort(-scores, kind="stable")[:limit]
    ranked = sorted(
        (int(index) for index in candidates),
        key=lambda index: (-float(scores[index]), str(cards[index]["incident_id"])),
    )
    return [index for index in ranked if scores[index] > 0]


def vote_service(
    scores: Sequence[float],
    cards: Sequence[Mapping[str, Any]],
    threshold: float,
) -> dict[str, Any] | None:
    """Услуга — сумма косинусов соседей; ничья — ближайший сосед, затем алфавит."""
    totals: dict[str, float] = {}
    nearest: dict[str, float] = {}
    for score, card in zip(scores, cards):
        label = str(card["service"])
        if not np.isfinite(score) or score <= 0:
            continue
        totals[label] = totals.get(label, 0.0) + float(score)
        nearest[label] = max(nearest.get(label, 0.0), float(score))
    if not totals:
        return None
    winner = sorted(totals, key=lambda label: (-totals[label], -nearest[label], label))[0]
    total = sum(totals.values())
    support = totals[winner] / total if total > 0 else 0.0
    return {
        "label": winner,
        "support": round(float(support), 6),
        "requires_review": bool(support < threshold),
    }


# --- журнал обратной связи ------------------------------------------------


class FeedbackLog:
    """Дописывающий журнал решений инженера и памятка последних запросов.

    Памятка живёт в памяти процесса: после перезапуска `request_id` неизвестен,
    и обратная связь по нему не принимается. Это ограничение, а не баг: хранить
    текст запроса в журнале нельзя, а без него нечего сопоставлять.
    """

    def __init__(self, path: str | Path, memo_size: int = 1000):
        self.path = Path(path)
        self.memo_size = int(memo_size)
        if self.memo_size < 1:
            raise AlphaError("config_invalid", "feedback.memo_size должен быть положительным", 500)
        self._recent: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
        self._lock = threading.Lock()

    def remember(self, response: Mapping[str, Any], request_hash: str) -> None:
        with self._lock:
            self._remember(response, request_hash)

    def _remember(self, response: Mapping[str, Any], request_hash: str) -> None:
        request_id = str(response["request_id"])
        self._recent[request_id] = {
            "request_hash": request_hash,
            "prediction": {
                "severity": _label_of(response.get("severity")),
                "service": _label_of(response.get("service")),
                "root_cause": _label_of(response.get("root_cause")),
            },
            "model_versions": response.get("model_versions", {}),
            "latency_ms": response.get("latency_ms"),
        }
        while len(self._recent) > self.memo_size:
            self._recent.popitem(last=False)

    def record(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            return self._record(payload)

    def _record(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        request_id = payload.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise AlphaError("request_id_required", "нужен request_id строкой", 422)
        remembered = self._recent.get(request_id)
        if remembered is None:
            raise AlphaError(
                "unknown_request_id",
                "request_id неизвестен: ответ старше перезапуска или не выдавался этим сервисом",
                404,
            )
        action = payload.get("action")
        if action not in DECISIONS:
            raise AlphaError("invalid_action", f"action должна быть одной из {list(DECISIONS)}", 422)
        proposed = payload.get("proposed")
        if proposed is not None:
            proposed = _validate_proposed(proposed)
        note = payload.get("note")
        if note is not None:
            if not isinstance(note, str):
                raise AlphaError("note_must_be_string", "note должен быть строкой", 422)
            if len(note) > MAX_NOTE_CHARS:
                raise AlphaError("note_too_long", f"note длиннее {MAX_NOTE_CHARS} символов", 422)

        record = {
            "request_id": request_id,
            "received_at": utc_now(),
            "request_hash": remembered["request_hash"],
            "prediction": remembered["prediction"],
            "decision": {"action": action, "proposed": proposed, "note": note},
            "model_versions": remembered["model_versions"],
            "latency_ms": remembered["latency_ms"],
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        except OSError as error:
            raise AlphaError("feedback_unavailable", f"журнал недоступен для записи: {error}", 503)
        return record


def _label_of(block: Any) -> str | None:
    if isinstance(block, Mapping) and block.get("label") is not None:
        return str(block["label"])
    return None


def _validate_proposed(proposed: Any) -> dict[str, str]:
    if not isinstance(proposed, dict) or not proposed:
        raise AlphaError("invalid_proposed", "proposed: нужен непустой объект меток", 422)
    allowed = {"severity": set(SEVERITIES), "service": set(SERVICES), "root_cause": set(ROOT_CAUSES)}
    unknown = sorted(set(proposed) - set(allowed))
    if unknown:
        raise AlphaError("invalid_proposed", f"неизвестные метки: {unknown}", 422)
    clean: dict[str, str] = {}
    for key, value in proposed.items():
        if not isinstance(value, str) or value not in allowed[key]:
            raise AlphaError("invalid_proposed", f"{key}: значение вне таксономии", 422)
        clean[key] = value
    return clean


# --- сервис ---------------------------------------------------------------


class AlphaService:
    """Загруженный артефакт и правило ответа. Один экземпляр на процесс."""

    def __init__(
        self,
        config: Mapping[str, Any],
        index: Mapping[str, Any],
        labels: Mapping[str, Any] | None,
        feedback: FeedbackLog,
        *,
        manifest_check: Mapping[str, Any] | None = None,
    ):
        self.config = config
        self.index = index
        self.labels = labels
        self.feedback = feedback
        self.manifest_check = dict(manifest_check or index.get("manifest", {}))
        self.impact = impact_table()
        self._cards = index["cards"]
        self._matrix = index["matrix"]
        self._vectorizer = index["vectorizer"]
        self._threshold = float(config["review"]["service_support_threshold"])

    @classmethod
    def from_files(
        cls,
        config: Mapping[str, Any],
        *,
        manifest_path: str | Path | None = None,
        ignore_labels: bool = False,
    ) -> "AlphaService":
        index_path = path_of(config, "index_artefact")
        if not index_path.exists():
            raise AlphaError("artefact_unavailable", f"нет файла индекса {index_path}", 503)
        try:
            index = joblib.load(index_path)
        except Exception as error:  # noqa: BLE001 - любое повреждение файла одинаково
            raise AlphaError("artefact_unavailable", f"индекс не читается: {error}", 503) from error
        if not isinstance(index, Mapping):
            raise AlphaError("artefact_corrupt", "индекс должен быть словарём", 503)
        for key in (
            "vectorizer",
            "matrix",
            "cards",
            "vocabulary_sha256",
            "model_versions",
            "build_id",
            "config_sha256",
        ):
            if key not in index:
                raise AlphaError("artefact_corrupt", f"в индексе нет поля {key}", 503)
        vectorizer = index["vectorizer"]
        if not callable(getattr(vectorizer, "transform", None)) or not callable(
            getattr(vectorizer, "get_feature_names_out", None)
        ):
            raise AlphaError("artefact_corrupt", "в индексе нет обученного словаря", 503)
        vocabulary_size = getattr(vectorizer, "vocabulary_", None)
        if not vocabulary_size:
            raise AlphaError("artefact_corrupt", "словарь индекса пуст", 503)
        matrix = index["matrix"]
        if not hasattr(matrix, "shape") or len(getattr(matrix, "shape", ())) != 2:
            raise AlphaError("artefact_corrupt", "матрица индекса не является двумерной", 503)
        if int(matrix.shape[1]) != len(vocabulary_size):
            raise AlphaError(
                "artefact_corrupt",
                "число столбцов матрицы не совпало с размером словаря",
                503,
            )
        cards = index["cards"]
        if not isinstance(cards, (list, tuple)) or len(cards) != int(matrix.shape[0]):
            raise AlphaError("artefact_corrupt", "число карточек не совпало с числом строк матрицы", 503)
        required_card = {"incident_id", "service", "root_cause", "severity", "description"}
        if any(not isinstance(card, Mapping) or not required_card <= set(card) for card in cards):
            raise AlphaError("artefact_corrupt", "карточка индекса не содержит обязательных полей", 503)
        if len({str(card["incident_id"]) for card in cards}) != len(cards):
            raise AlphaError("artefact_corrupt", "в индексе повторяются incident_id", 503)
        allowed = {
            "service": set(SERVICES),
            "root_cause": set(ROOT_CAUSES),
            "severity": set(SEVERITIES),
        }
        for card in cards:
            for field, values in allowed.items():
                if str(card[field]) not in values:
                    raise AlphaError("artefact_corrupt", f"карточка: {field} вне таксономии", 503)

        actual = vocabulary_hash(index["vectorizer"])
        if actual != index["vocabulary_sha256"]:
            raise AlphaError(
                "artefact_corrupt",
                "словарь в индексе не совпал со своим отпечатком: файл подменён или повреждён",
                503,
            )
        manifest = Path(manifest_path) if manifest_path else path_of(config, "manifest")
        manifest_block = check_manifest(index["vectorizer"], manifest)

        labels = None
        if not ignore_labels:
            labels_path = path_of(config, "labels_artefact")
            if labels_path.exists():
                try:
                    labels = joblib.load(labels_path)
                except Exception as error:  # noqa: BLE001
                    raise AlphaError("artefact_unavailable", f"файл меток не читается: {error}", 503) from error
                if not isinstance(labels, Mapping):
                    raise AlphaError("artefact_corrupt", "файл меток должен быть словарём", 503)
                for key in ("cause_model", "severity_model", "classes"):
                    if key not in labels:
                        raise AlphaError("artefact_corrupt", f"в файле меток нет поля {key}", 503)
                for key in ("cause_model", "severity_model"):
                    model = labels[key]
                    if not callable(getattr(model, "predict_proba", None)) or not hasattr(
                        model, "classes_"
                    ):
                        raise AlphaError("artefact_corrupt", f"{key} не является обученной моделью", 503)
                    target = "root_cause" if key == "cause_model" else "severity"
                    classes = {str(item) for item in getattr(model, "classes_", ())}
                    if not classes or not classes <= allowed[target]:
                        raise AlphaError(
                            "artefact_corrupt",
                            f"{key}: классы вне таксономии",
                            503,
                        )
                if labels.get("build_id") != index.get("build_id"):
                    raise AlphaError(
                        "artefact_corrupt",
                        "файл меток собран в другой сборке, чем индекс",
                        503,
                    )
                if labels.get("config_sha256") != index.get("config_sha256"):
                    raise AlphaError(
                        "artefact_corrupt",
                        "файл меток собран с другой конфигурацией, чем индекс",
                        503,
                    )

        feedback = FeedbackLog(path_of(config, "feedback_log"), config["feedback"]["memo_size"])
        return cls(config, index, labels, feedback, manifest_check=manifest_block)

    @property
    def versions(self) -> dict[str, Any]:
        return dict(self.index.get("model_versions", MODEL_VERSIONS))

    def health(self) -> dict[str, Any]:
        loaded_sha = str(self.config["config_sha256"])
        built_sha = self.index.get("config_sha256")
        return {
            "status": "ok" if self.labels is not None else "degraded",
            "alpha_version": ALPHA_VERSION,
            "config_version": str(self.config["config_version"]),
            "config_sha256": loaded_sha,
            "build_config_sha256": built_sha,
            "config_matches_build": loaded_sha == built_sha,
            "index": {
                "cards": int(len(self._cards)),
                "vocabulary_size": int(len(self._vectorizer.vocabulary_)),
                "built_at": self.index.get("built_at"),
            },
            "labels": {"available": self.labels is not None},
            "manifest": dict(self.manifest_check),
            "model_versions": self.versions,
        }

    def predict(self, request: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        started = time.perf_counter()

        def elapsed() -> float:
            """Время ответа считается на момент сборки тела, а не после векторизации."""
            return round((time.perf_counter() - started) * 1000.0, 3)

        title = request.get("title") if "title" in request else ""
        description = request.get("description")
        if title is None:
            title = ""
        if not isinstance(title, str):
            raise AlphaError("field_must_be_string", "title должен быть строкой", 422)
        if description is None:
            raise AlphaError("description_required", "description обязателен", 422)
        if not isinstance(description, str):
            raise AlphaError("field_must_be_string", "description должен быть строкой", 422)
        title = title.strip()
        description = description.strip()
        if not description:
            raise AlphaError("description_required", "description не может быть пустым", 422)
        if len(title) > int(self.config["limits"]["max_title_chars"]):
            raise AlphaError(
                "title_too_long",
                f"title длиннее {self.config['limits']['max_title_chars']} символов",
                413,
            )

        text = normalise(f"{title} {description}" if title else description)
        char_len = len(text)
        # Словом считается токен хотя бы с одной буквой или цифрой: строка из
        # тире не должна проходить порог «пять слов» и получать пустой ответ.
        words = [token for token in text.split() if any(char.isalnum() for char in token)]
        token_count = len(words)
        if char_len > int(self.config["limits"]["max_query_chars"]):
            raise AlphaError(
                "too_long",
                f"запрос длиннее {self.config['limits']['max_query_chars']} символов; текст не обрезается",
                413,
            )
        if token_count < int(self.config["limits"]["min_query_words"]):
            raise AlphaError(
                "too_short",
                f"в запросе {token_count} слов, нужно не меньше {self.config['limits']['min_query_words']}",
                422,
            )

        request_id = uuid.uuid4().hex
        request_hash = sha256_bytes(text.encode("utf-8"))
        row = self._vectorizer.transform([text])
        passthrough: dict[str, str] = {}
        for key in ("monitoring_source", "region"):
            value = request.get(key)
            if value is None:
                continue
            if not isinstance(value, str):
                raise AlphaError("field_must_be_string", f"{key} должен быть строкой", 422)
            passthrough[key] = value
        base = {
            "request_id": request_id,
            "input": {
                "char_len": char_len,
                "token_count": token_count,
                "title_used": bool(title),
                **passthrough,
            },
            "catalogue_policy": CATALOGUE_POLICY,
            "model_versions": self.versions,
            "human_decision_required": True,
            "disclaimer": DISCLAIMER,
        }

        if row.nnz == 0:
            response = {
                **base,
                "status": "no_matches",
                "severity": None,
                "service": None,
                "root_cause": None,
                "similar_incidents": [],
                "review_reasons": ["no_matches"],
                "degraded": [],
                "latency_ms": elapsed(),
            }
            self.feedback.remember(response, request_hash)
            return 200, response

        scores = np.asarray((row @ self._matrix.T).toarray()).ravel()
        order = top_matches(scores, self._cards, int(self.config["limits"]["top_k"]))
        if not order:
            response = {
                **base,
                "status": "no_matches",
                "severity": None,
                "service": None,
                "root_cause": None,
                "similar_incidents": [],
                "review_reasons": ["no_matches"],
                "degraded": [],
                "latency_ms": elapsed(),
            }
            self.feedback.remember(response, request_hash)
            return 200, response

        max_excerpt = int(self.config["limits"]["max_excerpt_chars"])
        similar = []
        for index in order:
            card = self._cards[index]
            similar.append(
                {
                    "incident_id": str(card["incident_id"]),
                    "score": round(float(scores[index]), 6),
                    "service": str(card["service"]),
                    "root_cause": str(card["root_cause"]),
                    "severity": str(card["severity"]),
                    "created_at": str(card.get("created_at", "")),
                    "excerpt": str(card["description"])[:max_excerpt],
                }
            )

        if self.labels is None:
            response = {
                **base,
                "status": "fallback",
                "severity": None,
                "service": None,
                "root_cause": None,
                "similar_incidents": similar,
                "review_reasons": ["labels_unavailable"],
                "degraded": ["labels_unavailable"],
                "latency_ms": elapsed(),
            }
            self.feedback.remember(response, request_hash)
            return 200, response

        reasons: list[str] = []
        severity = self._severity(text, row)
        if severity is not None:
            if severity["basis"] == "classifier":
                reasons.append("severity_from_classifier")
        service = vote_service(
            [float(scores[index]) for index in order],
            [self._cards[index] for index in order],
            self._threshold,
        )
        if service is not None and service["requires_review"]:
            reasons.append("service_split_vote")
        cause = self._cause(row)
        if cause is not None:
            reasons.append("root_cause_always_review")

        response = {
            **base,
            "status": "ok",
            "severity": severity,
            "service": service,
            "root_cause": cause,
            "similar_incidents": similar,
            "review_reasons": reasons,
            "degraded": [],
            "latency_ms": elapsed(),
        }
        self.feedback.remember(response, request_hash)
        return 200, response

    def _severity(self, text: str, row) -> dict[str, Any] | None:
        rule = match_impact(text, self.impact)
        if rule is not None:
            return {
                "label": rule,
                "basis": "impact_phrase",
                "confidence": None,
                "requires_review": False,
            }
        label, confidence = self._predict(self.labels["severity_model"], row)
        if label is None:
            return None
        return {
            "label": label,
            "basis": "classifier",
            "confidence": confidence,
            "requires_review": True,
        }

    def _cause(self, row) -> dict[str, Any] | None:
        label, confidence = self._predict(self.labels["cause_model"], row)
        if label is None:
            return None
        return {"label": label, "confidence": confidence, "requires_review": True}

    @staticmethod
    def _predict(model, row) -> tuple[str | None, float | None]:
        probabilities = np.asarray(model.predict_proba(row))[0]
        if probabilities.size == 0:
            return None, None
        index = int(np.argmax(probabilities))
        return str(model.classes_[index]), round(float(probabilities[index]), 6)


def read_examples(path: str | Path) -> list[dict[str, Any]]:
    """Читает файл с набором запросов для команд `predict --file` и отчётов."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AlphaError("examples_invalid", f"файл примеров не читается: {error}", 422) from error
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise AlphaError("examples_invalid", "ожидается объект или список объектов", 422)
    return payload


def find_secret_like(text: str) -> list[str]:
    """Ищет в тексте пары «ключ: значение» для проверки, что секретов нет.

    Функция нужна тестам и отчёту: она не доказывает отсутствие секретов, но
    ловит самый частый случай — ключ, положенный в конфигурацию.
    """
    pattern = re.compile(
        r"[\"']?(api[_-]?key|token|secret|password)[\"']?\s*[:=]\s*[\"']?\S+",
        re.IGNORECASE,
    )
    return [match.group(0) for match in pattern.finditer(text)]
