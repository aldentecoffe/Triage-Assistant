"""HTTP-интерфейс alpha 1.0 и точка входа модуля.

Контракт: `docs/lab11/contract.md`. Сервер — тонкая обёртка над
`AlphaService`: проверка типов и лимитов живёт в Pydantic и в ядре, ответ
собирается в ядре, а здесь остаются коды ошибок и форма JSON.

Запуск из корня репозитория:
    python src/alpha_api.py build
    python src/alpha_api.py predict --json '{"description": "..."}'
    python src/alpha_api.py serve
    python src/alpha_api.py check
    python src/alpha_api.py examples
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

from alpha_core import (
    ALPHA_VERSION,
    AlphaError,
    AlphaService,
    build_from_config,
    load_config,
    path_of,
    read_examples,
)
from knowledge_layer import CONTRACT_VERSION

DEFAULT_CONFIG = "config/alpha.json"
JSON_PATHS = {"/predict", "/feedback"}
REVIEW_PREFIX = "/review"


# --- схемы запросов -------------------------------------------------------


class PredictRequest(BaseModel):
    """Вход по контракту ЛР 10: лишние поля запрещены, типы проверяются."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    description: str
    monitoring_source: str | None = None
    region: str | None = None


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    action: str
    proposed: dict[str, str] | None = None
    note: str | None = None
    actor: str | None = None
    actor_role: str | None = None
    incident_id: str | None = None


class ReviewDecisionRequest(BaseModel):
    """Решение ответственного: действие, причина и заявленная роль."""

    model_config = ConfigDict(extra="forbid")

    action: str
    actor: str
    actor_role: str
    reason: str


# --- ошибки ---------------------------------------------------------------


def _error_payload(error: AlphaError, request_id: str | None = None) -> dict[str, Any]:
    payload = error.payload()
    payload["request_id"] = request_id or uuid.uuid4().hex
    return payload


def _validation_error(exc: RequestValidationError) -> AlphaError:
    """Переводит ошибку Pydantic в код контракта, а не отдаёт её наружу как есть."""
    errors = exc.errors()
    if not errors:
        return AlphaError("invalid_field", "тело запроса не прошло проверку", 422)
    first = errors[0]
    kind = str(first.get("type", ""))
    location = tuple(first.get("loc", ()))
    name = str(location[-1]) if location else "body"

    if kind == "json_invalid":
        return AlphaError("invalid_json", "тело не разбирается как JSON", 400)
    if kind in {"model_type", "model_attributes_type", "dict_type"} and "proposed" in location:
        return AlphaError("invalid_proposed", "proposed должен быть объектом меток", 422)
    if kind in {"model_type", "model_attributes_type", "dict_type"} or (
        kind == "missing" and name == "body"
    ):
        return AlphaError("object_required", "тело должно быть JSON-объектом", 400)
    if kind == "extra_forbidden":
        return AlphaError("unexpected_field", f"лишнее поле {name}", 422)
    if kind == "string_type" and "proposed" in location:
        return AlphaError("invalid_proposed", "proposed: значения должны быть строками", 422)
    if kind == "string_type" and name == "note":
        return AlphaError("note_must_be_string", "note должен быть строкой", 422)
    if kind == "string_type":
        return AlphaError("field_must_be_string", f"{name} должен быть строкой", 422)
    if kind == "missing" and name == "description":
        return AlphaError("description_required", "description обязателен", 422)
    if kind == "missing" and name == "request_id":
        return AlphaError("request_id_required", "нужен request_id строкой", 422)
    if kind == "missing" and name == "action":
        return AlphaError("invalid_action", "action обязательна", 422)
    if kind in {"int_parsing", "int_type", "int_from_float"} and "limit" in location:
        return AlphaError("invalid_limit", "limit: нужно целое число", 422)
    if kind == "missing" and name in {"actor", "actor_role"}:
        return AlphaError("actor_required", f"нужно поле {name}: у решения должна быть заявленная роль", 422)
    if kind == "missing" and name == "reason":
        return AlphaError("review_reason_required", "причина решения обязательна", 422)
    if kind == "missing":
        return AlphaError("invalid_field", f"нет поля {name}", 422)
    return AlphaError("invalid_field", f"{name}: {first.get('msg', 'ошибка проверки')}", 422)


def _error_response(error: AlphaError, headers: Mapping[str, str] | None = None) -> JSONResponse:
    """JSON-ошибка с явным charset: middleware может вернуть её до call_next."""
    payload = _error_payload(error)
    merged = {"content-type": "application/json; charset=utf-8"}
    if headers:
        merged.update(headers)
    return JSONResponse(status_code=error.http_status, content=payload, headers=merged)


def create_app(
    *,
    config: Mapping[str, Any] | None = None,
    config_path: str | Path | None = None,
    service: AlphaService | None = None,
) -> FastAPI:
    """Создаёт приложение. Отсутствие артефакта не мешает старту: ответ 503."""
    if config is None:
        config = load_config(config_path or DEFAULT_CONFIG)
    load_error: AlphaError | None = None
    if service is None:
        try:
            service = AlphaService.from_files(config)
        except AlphaError as error:
            load_error = error

    app = FastAPI(
        title="SRE Triage Assistant alpha",
        version=ALPHA_VERSION,
        description=(
            "Локальный модуль триажа инцидентов: критичность, услуга, корневая причина "
            "и top-3 похожих карточек. Все вычисления локальны, внешних вызовов нет."
        ),
    )
    app.state.config = config
    app.state.alpha = service
    app.state.load_error = load_error

    def required_service() -> AlphaService:
        if app.state.alpha is None:
            raise app.state.load_error or AlphaError(
                "artefact_unavailable", "артефакт не загружен", 503
            )
        return app.state.alpha

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method == "POST" and (
            request.url.path in JSON_PATHS or request.url.path.startswith(REVIEW_PREFIX + "/")
        ):
            content_type = request.headers.get("content-type", "").lower()
            media_type = content_type.split(";", 1)[0].strip()
            if media_type != "application/json":
                return _error_response(
                    AlphaError("unsupported_media_type", "нужен Content-Type: application/json", 415)
                )
            declared = request.headers.get("content-length")
            if declared is not None:
                try:
                    size = int(declared)
                except ValueError:
                    size = 0
                if size > int(config["limits"]["max_body_bytes"]):
                    return _error_response(
                        AlphaError(
                            "body_too_large",
                            f"тело больше {config['limits']['max_body_bytes']} байт",
                            413,
                        )
                    )
        response = await call_next(request)
        # PowerShell 5.1 без charset читает JSON как Windows-1251 и ломает
        # кириллицу в ответе. Явный charset снимает догадку у клиента.
        if response.headers.get("content-type", "").startswith("application/json"):
            response.headers["content-type"] = "application/json; charset=utf-8"
        return response

    @app.exception_handler(AlphaError)
    async def alpha_error_handler(request: Request, error: AlphaError):
        return _error_response(error)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, error: RequestValidationError):
        return _error_response(_validation_error(error))

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, error: StarletteHTTPException):
        if error.status_code == 404:
            code = "not_found"
        elif error.status_code == 405:
            code = "method_not_allowed"
        else:
            code = "http_error"
        converted = AlphaError(code, str(error.detail), error.status_code)
        headers = dict(getattr(error, "headers", None) or {})
        return _error_response(converted, headers)

    @app.get("/")
    def index():
        return {
            "service": "SRE Triage Assistant alpha",
            "alpha_version": ALPHA_VERSION,
            "contract_version": CONTRACT_VERSION,
            "config_version": config["config_version"],
            "endpoints": [
                "GET /health",
                "POST /predict",
                "POST /feedback",
                "GET /review/queue",
                "GET /review/{item_id}",
                "POST /review/{item_id}",
                "GET /docs",
            ],
            "model_versions": (app.state.alpha.versions if app.state.alpha else None),
            "knowledge": (app.state.alpha.knowledge.summary() if app.state.alpha else None),
            "disclaimer": "метка рекомендательная; решение принимает инженер",
        }

    @app.get("/health")
    def health():
        if app.state.alpha is None:
            error = app.state.load_error or AlphaError("artefact_unavailable", "артефакт не загружен", 503)
            return JSONResponse(status_code=503, content=_error_payload(error))
        return app.state.alpha.health()

    @app.post("/predict")
    def predict(payload: PredictRequest):
        alpha = required_service()
        status, body = alpha.predict(payload.model_dump(exclude_none=True))
        return JSONResponse(status_code=status, content=body)

    @app.post("/feedback")
    def feedback(payload: FeedbackRequest):
        alpha = required_service()
        record = alpha.feedback.record(payload.model_dump(exclude_none=True))
        return {
            "status": record["status"],
            "request_id": record["request_id"],
            "item_id": record.get("item_id"),
            "actor_role": record.get("actor_role"),
            "received_at": record["received_at"],
            "model_updated": False,
            "data_version_changed": False,
            "record": record,
        }

    @app.get("/review/queue")
    def review_queue(limit: int = 50):
        return required_service().review_queue(limit)

    @app.get("/review/{item_id}")
    def review_item(item_id: str):
        return required_service().review_item(item_id)

    @app.post("/review/{item_id}")
    def review_decision(item_id: str, payload: ReviewDecisionRequest):
        return required_service().review_decision(item_id, payload.model_dump())

    return app


# --- набор сложных случаев ------------------------------------------------


@dataclass(frozen=True)
class Case:
    name: str
    why: str
    method: str
    path: str
    expect_status: int
    payload: dict[str, Any] | None = None
    raw: bytes | None = None
    headers: dict[str, str] | None = None
    expect_error: str | None = None
    expect: dict[str, Any] = field(default_factory=dict)
    target: str = "main"


NORMAL_REQUEST = {
    "title": "Не открывается карточка клиента в BSS",
    "description": (
        "После обновления интеграции BSS с CRM карточка клиента не открывается, "
        "операторы не могут оформить заказ на подключение тарифа, API заказов "
        "отвечает ошибкой."
    ),
    "monitoring_source": "Prometheus",
    "region": "Краснодар",
}

RULE_MISS_REQUEST = {
    "title": "Личный кабинет отвечает дольше минуты",
    "description": (
        "После вечернего релиза часть запросов к API заказов завершается ошибкой 504, "
        "задержка выросла до 30 секунд, дежурная смена подтвердила проблему."
    ),
}

ENGLISH_REQUEST = {
    "title": "BSS order flow is down",
    "description": (
        "In BSS operators cannot place orders for a new tariff; the client card does "
        "not open and part of the requests are processed manually."
    ),
}

UNKNOWN_LANGUAGE_REQUEST = {
    "description": (
        "Şebeke düğümü arıza veriyor, hizmetler kullanılamıyor, ekip bilgilendirildi "
        "ve yedek hat devreye alınıyor."
    )
}

TOO_LONG_TEXT = "сбой " * 900  # 4 500 символов, больше лимита 4 000


CASES: tuple[Case, ...] = (
    Case(
        name="normal",
        why="Обычный сценарий: в тексте есть фраза последствия из таблицы",
        method="POST",
        path="/predict",
        payload=NORMAL_REQUEST,
        expect_status=200,
        expect={
            "status": "ok",
            "severity.label": "P2",
            "severity.basis": "impact_phrase",
            "human_decision_required": True,
        },
    ),
    Case(
        name="rule_miss",
        why="Фразы последствия нет: критичность берётся у классификатора и помечается",
        method="POST",
        path="/predict",
        payload=RULE_MISS_REQUEST,
        expect_status=200,
        expect={
            "status": "ok",
            "severity.basis": "classifier",
            "severity.requires_review": True,
        },
    ),
    Case(
        name="english_phrase",
        why="Английская фраза последствия находится в той же таблице",
        method="POST",
        path="/predict",
        payload=ENGLISH_REQUEST,
        expect_status=200,
        expect={"status": "ok", "severity.label": "P2", "severity.basis": "impact_phrase"},
    ),
    Case(
        name="unknown_language",
        why="Неизвестный язык: ни одного слова в словаре train",
        method="POST",
        path="/predict",
        payload=UNKNOWN_LANGUAGE_REQUEST,
        expect_status=200,
        expect={"status": "no_matches", "similar_incidents": []},
    ),
    Case(
        name="empty",
        why="Пустая строка после удаления пробелов — ошибка входа, а не пустой ответ",
        method="POST",
        path="/predict",
        payload={"description": "   "},
        expect_status=422,
        expect_error="description_required",
    ),
    Case(
        name="too_short",
        why="Меньше пяти слов: модель не на чем строить ответ",
        method="POST",
        path="/predict",
        payload={"description": "сеть упала"},
        expect_status=422,
        expect_error="too_short",
    ),
    Case(
        name="too_long",
        why="Текст больше 4 000 символов не обрезается молча",
        method="POST",
        path="/predict",
        payload={"description": TOO_LONG_TEXT},
        expect_status=413,
        expect_error="too_long",
    ),
    Case(
        name="bad_type",
        why="Число вместо строки — неверный тип поля",
        method="POST",
        path="/predict",
        payload={"description": 42},
        expect_status=422,
        expect_error="field_must_be_string",
    ),
    Case(
        name="array_body",
        why="Массив вместо объекта: контракт описывает объект",
        method="POST",
        path="/predict",
        payload=[],
        expect_status=400,
        expect_error="object_required",
    ),
    Case(
        name="unexpected_field",
        why="Лишнее поле запрещено: иначе клиент думает, что оно учитывается",
        method="POST",
        path="/predict",
        payload={"description": "сеть оператора отвечает медленно на запросы регистрации", "priority": 1},
        expect_status=422,
        expect_error="unexpected_field",
    ),
    Case(
        name="invalid_json",
        why="Тело не разбирается как JSON",
        method="POST",
        path="/predict",
        raw=b"{",
        headers={"content-type": "application/json"},
        expect_status=400,
        expect_error="invalid_json",
    ),
    Case(
        name="wrong_content_type",
        why="Неверный Content-Type: тело не считается JSON",
        method="POST",
        path="/predict",
        raw=b"description=network down",
        headers={"content-type": "text/plain"},
        expect_status=415,
        expect_error="unsupported_media_type",
    ),
    Case(
        name="body_too_large",
        why="Тело больше лимита отклоняется до разбора",
        method="POST",
        path="/predict",
        raw=b"x" * 70000,
        headers={"content-type": "application/json"},
        expect_status=413,
        expect_error="body_too_large",
    ),
    Case(
        name="unknown_path",
        why="Неизвестный путь возвращает 404, а не пустой ответ поиска",
        method="GET",
        path="/search",
        expect_status=404,
        expect_error="not_found",
    ),
)


FALLBACK_CASE = Case(
    name="fallback",
    why="Файл меток недоступен: top-3 работает, метки пустые, статус fallback",
    method="POST",
    path="/predict",
    payload=NORMAL_REQUEST,
    expect_status=200,
    expect={"status": "fallback", "severity": None, "service": None, "root_cause": None},
    target="fallback",
)


def _case_kwargs(case: Case) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if case.payload is not None:
        kwargs["json"] = case.payload
    if case.raw is not None:
        kwargs["content"] = case.raw
    if case.headers:
        kwargs["headers"] = case.headers
    return kwargs


def _lookup(body: Any, dotted: str) -> Any:
    current = body
    for part in dotted.split("."):
        if isinstance(current, Mapping):
            current = current.get(part)
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return None
    return current


def _short_actual(status_code: int, body: Mapping[str, Any]) -> str:
    if body.get("error"):
        return f"HTTP {status_code}, {body['error']}"
    parts = [f"HTTP {status_code}", f"status {body.get('status')}"]
    for key in ("severity", "service", "root_cause"):
        block = body.get(key)
        if isinstance(block, Mapping) and block.get("label") is not None:
            parts.append(f"{key} {block['label']}")
    similar = body.get("similar_incidents")
    if isinstance(similar, list):
        parts.append(f"похожих {len(similar)}")
    return ", ".join(parts)


def execute_case(client, case: Case) -> dict[str, Any]:
    response = client.request(case.method, case.path, **_case_kwargs(case))
    try:
        body = response.json()
    except ValueError:
        body = {"raw": response.text}
    problems: list[str] = []
    if response.status_code != case.expect_status:
        problems.append(f"HTTP {response.status_code}, ожидался {case.expect_status}")
    if case.expect_error is not None and body.get("error") != case.expect_error:
        problems.append(f"error {body.get('error')!r}, ожидался {case.expect_error!r}")
    for path, expected in case.expect.items():
        actual = _lookup(body, path)
        if actual != expected:
            problems.append(f"{path}: {actual!r}, ожидалось {expected!r}")
    return {
        "case": case.name,
        "why": case.why,
        "target": case.target,
        "request": {
            "method": case.method,
            "path": case.path,
            "payload": case.payload,
            "raw_bytes": len(case.raw) if case.raw is not None else None,
            "raw_sha256": hashlib.sha256(case.raw).hexdigest() if case.raw is not None else None,
            "content_type": (case.headers or {}).get("content-type"),
        },
        "expected": {
            "http_status": case.expect_status,
            "error": case.expect_error,
            **case.expect,
        },
        "actual": {
            "http_status": response.status_code,
            "status": body.get("status"),
            "error": body.get("error"),
            "summary": _short_actual(response.status_code, body),
        },
        "response": body,
        "passed": not problems,
        "problems": problems,
    }


def run_feedback_cases(client, service: AlphaService) -> list[dict[str, Any]]:
    """Обратная связь: правка, эскалация, отказы и границы полномочий."""
    status, body = service.predict(NORMAL_REQUEST)
    request_id = str(body["request_id"])
    scenarios = (
        (
            "feedback_override",
            {
                "request_id": request_id,
                "action": "override",
                "proposed": {"severity": "P3"},
                "note": "проверено вручную",
                "actor": "sre_demo",
                "actor_role": "on_call_engineer",
                "incident_id": "I000004",
            },
            200,
            "pending_review",
            None,
        ),
        (
            "feedback_override_without_actor",
            {"request_id": request_id, "action": "override", "proposed": {"severity": "P3"}},
            422,
            None,
            "actor_required",
        ),
        (
            "feedback_override_without_proposed",
            {
                "request_id": request_id,
                "action": "override",
                "actor": "sre_demo",
                "actor_role": "on_call_engineer",
            },
            422,
            None,
            "proposed_required",
        ),
        (
            "feedback_proposed_on_accept",
            {
                "request_id": request_id,
                "action": "accept",
                "proposed": {"service": "billing"},
                "actor": "sre_demo",
                "actor_role": "on_call_engineer",
            },
            422,
            None,
            "proposed_not_allowed",
        ),
        (
            "feedback_unknown_id",
            {"request_id": "0" * 32, "action": "accept"},
            404,
            None,
            "unknown_request_id",
        ),
        (
            "feedback_invalid_action",
            {"request_id": request_id, "action": "approve"},
            422,
            None,
            "invalid_action",
        ),
        (
            "feedback_invalid_label",
            {
                "request_id": request_id,
                "action": "override",
                "proposed": {"service": "unknown"},
                "actor": "sre_demo",
                "actor_role": "on_call_engineer",
            },
            422,
            None,
            "invalid_proposed",
        ),
        (
            "feedback_bad_incident_id",
            {
                "request_id": request_id,
                "action": "escalate",
                "actor": "sre_demo",
                "actor_role": "on_call_engineer",
                "incident_id": "42",
            },
            422,
            None,
            "incident_id_invalid",
        ),
    )
    results = []
    for name, payload, expected_status, expected_state, expected_error in scenarios:
        response = client.post("/feedback", json=payload)
        data = response.json()
        problems = []
        if response.status_code != expected_status:
            problems.append(f"HTTP {response.status_code}, ожидался {expected_status}")
        if expected_state is not None and data.get("status") != expected_state:
            problems.append(f"status {data.get('status')!r}, ожидался {expected_state!r}")
        if expected_error is not None and data.get("error") != expected_error:
            problems.append(f"error {data.get('error')!r}, ожидался {expected_error!r}")
        results.append(
            {
                "case": name,
                "why": "Обратная связь: правка и эскалация уходят в очередь, остальное пишется как решение инженера",
                "target": "main",
                "request": {"method": "POST", "path": "/feedback", "payload": payload},
                "expected": {"http_status": expected_status, "error": expected_error},
                "actual": {
                    "http_status": response.status_code,
                    "status": data.get("status"),
                    "error": data.get("error"),
                    "summary": _short_actual(response.status_code, data),
                },
                "response": data,
                "passed": not problems,
                "problems": problems,
            }
        )
    return results


def _case_result(
    name: str,
    *,
    why: str,
    method: str,
    path: str,
    payload: Mapping[str, Any] | None,
    expected_status: int,
    expected: Mapping[str, Any],
    response,
    extra_problems: list[str] | None = None,
) -> dict[str, Any]:
    """Единая запись случая: запрос, ожидание, факт, вердикт."""
    data = response.json()
    problems = list(extra_problems or [])
    if response.status_code != expected_status:
        problems.append(f"HTTP {response.status_code}, ожидался {expected_status}")
    for key, value in expected.items():
        if data.get(key) != value:
            problems.append(f"{key} {data.get(key)!r}, ожидался {value!r}")
    return {
        "case": name,
        "why": why,
        "target": "main",
        "request": {"method": method, "path": path, "payload": payload},
        "expected": {"http_status": expected_status, **dict(expected)},
        "actual": {
            "http_status": response.status_code,
            "status": data.get("status"),
            "error": data.get("error"),
            "summary": _short_actual(response.status_code, data),
        },
        "response": data,
        "passed": not problems,
        "problems": problems,
    }


def run_review_cases(client) -> list[dict[str, Any]]:
    """Очередь и решения: роли, автор правки, повтор и переход состояния."""
    results: list[dict[str, Any]] = []
    prediction = client.post("/predict", json=NORMAL_REQUEST).json()
    request_id = str(prediction["request_id"])
    created = client.post(
        "/feedback",
        json={
            "request_id": request_id,
            "action": "override",
            "proposed": {"root_cause": "change"},
            "note": "похоже на релиз, проверьте",
            "actor": "sre_demo",
            "actor_role": "on_call_engineer",
            "incident_id": "I000004",
        },
    )
    item_id = str(created.json().get("item_id") or "")

    queue = client.get("/review/queue")
    results.append(
        _case_result(
            "review_queue_pending",
            why="Очередь показывает элемент, созданный правкой инженера",
            method="GET",
            path="/review/queue",
            payload=None,
            expected_status=200,
            expected={"status": "ok", "state": "pending_review"},
            response=queue,
            extra_problems=(
                [] if any(item.get("item_id") == item_id for item in queue.json().get("items", [])) else [
                    f"элемент {item_id} не найден в очереди"
                ]
            ),
        )
    )

    wrong_role = client.post(
        f"/review/{item_id}",
        json={"action": "approve", "actor": "sre_demo", "actor_role": "on_call_engineer", "reason": "согласен с правкой"},
    )
    results.append(
        _case_result(
            "review_wrong_role",
            why="Правку утверждает ответственный, а не автор предложения",
            method="POST",
            path=f"/review/{item_id}",
            payload={"action": "approve", "actor": "sre_demo", "actor_role": "on_call_engineer"},
            expected_status=403,
            expected={"error": "review_role_forbidden"},
            response=wrong_role,
        )
    )

    self_approval = client.post(
        f"/review/{item_id}",
        json={"action": "approve", "actor": "sre_demo", "actor_role": "incident_manager", "reason": "согласен с правкой"},
    )
    results.append(
        _case_result(
            "review_self_approval",
            why="Даже с ролью ответственного автор не утверждает свою правку",
            method="POST",
            path=f"/review/{item_id}",
            payload={"action": "approve", "actor": "sre_demo", "actor_role": "incident_manager"},
            expected_status=403,
            expected={"error": "review_self_approval"},
            response=self_approval,
        )
    )

    short_reason = client.post(
        f"/review/{item_id}",
        json={"action": "approve", "actor": "manager_demo", "actor_role": "incident_manager", "reason": "ок"},
    )
    results.append(
        _case_result(
            "review_reason_too_short",
            why="Решение без объяснимой причины не принимается",
            method="POST",
            path=f"/review/{item_id}",
            payload={"action": "approve", "actor": "manager_demo", "reason": "ок"},
            expected_status=422,
            expected={"error": "review_reason_required"},
            response=short_reason,
        )
    )

    approved = client.post(
        f"/review/{item_id}",
        json={
            "action": "approve",
            "actor": "manager_demo",
            "actor_role": "incident_manager",
            "reason": "правило причины подтверждает релиз, метка принята",
        },
    )
    results.append(
        _case_result(
            "review_approve",
            why="Ответственный утверждает правку; данные и модель не меняются",
            method="POST",
            path=f"/review/{item_id}",
            payload={"action": "approve", "actor": "manager_demo", "actor_role": "incident_manager"},
            expected_status=200,
            expected={"status": "ok", "applied_to_dataset": False, "model_updated": False},
            response=approved,
            extra_problems=(
                [] if (approved.json().get("item") or {}).get("state") == "approved" else ["элемент не перешёл в approved"]
            ),
        )
    )

    repeated = client.post(
        f"/review/{item_id}",
        json={
            "action": "approve",
            "actor": "manager_demo",
            "actor_role": "incident_manager",
            "reason": "правило причины подтверждает релиз, метка принята",
        },
    )
    results.append(
        _case_result(
            "review_idempotent",
            why="Повтор того же решения не создаёт второе событие",
            method="POST",
            path=f"/review/{item_id}",
            payload={"action": "approve", "actor": "manager_demo"},
            expected_status=200,
            expected={"status": "ok", "idempotent": True},
            response=repeated,
        )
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
    results.append(
        _case_result(
            "review_transition_forbidden",
            why="Закрытый элемент не переоткрывается: история решений не переписывается",
            method="POST",
            path=f"/review/{item_id}",
            payload={"action": "reject", "actor": "manager_demo2"},
            expected_status=409,
            expected={"error": "review_transition_forbidden"},
            response=conflict,
        )
    )

    unknown = client.get("/review/rv_000000000000")
    results.append(
        _case_result(
            "review_unknown_item",
            why="Неизвестный элемент очереди — явная ошибка, а не пустой ответ",
            method="GET",
            path="/review/rv_000000000000",
            payload=None,
            expected_status=404,
            expected={"error": "review_not_found"},
            response=unknown,
        )
    )
    return results


def run_cases(config: Mapping[str, Any]) -> dict[str, Any]:
    """Прогоняет набор случаев через ASGI-приложение, без живого порта.

    Запуск идёт с временным журналом обратной связи: проверка не должна
    дописывать записи в рабочий `data/feedback/feedback.jsonl`.
    """
    import tempfile

    from fastapi.testclient import TestClient

    with tempfile.TemporaryDirectory(prefix="alpha-cases-") as temporary:
        run_config = dict(config)
        run_config["paths"] = dict(config["paths"])
        run_config["paths"]["feedback_log"] = str(Path(temporary) / "feedback.jsonl")
        service = AlphaService.from_files(run_config)
        fallback_service = AlphaService.from_files(run_config, ignore_labels=True)
        main_app = create_app(config=config, service=service)
        fallback_app = create_app(config=config, service=fallback_service)

        results: list[dict[str, Any]] = []
        with TestClient(main_app) as main, TestClient(fallback_app) as fallback:
            for case in CASES:
                client = main if case.target == "main" else fallback
                results.append(execute_case(client, case))
            results.append(execute_case(fallback, FALLBACK_CASE))
            feedback_results = run_feedback_cases(main, service)
            results.extend(feedback_results)
            results.extend(run_review_cases(main))

    failed = [item["case"] for item in results if not item["passed"]]
    feedback_record = next(
        (
            item["response"].get("record")
            for item in feedback_results
            if item["case"] == "feedback_override"
        ),
        None,
    )
    return {
        "alpha_version": ALPHA_VERSION,
        "config_version": config["config_version"],
        "config_sha256": config["config_sha256"],
        "build_id": service.index.get("build_id"),
        "model_versions": service.versions,
        "feedback_example": feedback_record,
        "summary": {"total": len(results), "passed": len(results) - len(failed), "failed": failed},
        "cases": results,
    }


# --- отчёты ---------------------------------------------------------------


def _md_cell(text: str, limit: int = 170) -> str:
    value = " ".join(str(text).split())
    if len(value) > limit:
        value = value[: limit - 1] + "…"
    return value.replace("|", "\\|")


def render_cases(run: Mapping[str, Any], path: Path) -> None:
    lines = [
        "# Сложные случаи alpha (контракт 1.1)",
        "",
        "Таблица собрана командой `python src/alpha_api.py examples`: ожидание задано в коде",
        "(`src/alpha_api.py`, `CASES`), факт — ответ ASGI-приложения на этот запрос. Полный",
        "машиночитаемый прогон с телами ответов лежит в `results/cases_results.json`,",
        "примеры запросов и ответов — в `results/api_examples.json`.",
        "",
        f"Итог прогона: {run['summary']['passed']} из {run['summary']['total']} случаев совпали.",
        "",
        "| Случай | Вход | Ожидание | Факт | Итог | Основание |",
        "|---|---|---|---|---|---|",
    ]
    for item in run["cases"]:
        expected = f"HTTP {item['expected']['http_status']}"
        if item["expected"].get("error"):
            expected += f", {item['expected']['error']}"
        for key, value in item["expected"].items():
            if key in {"http_status", "error"} or value is None:
                continue
            expected += f", {key}={json.dumps(value, ensure_ascii=False)}"
        verdict = "совпало" if item["passed"] else "расхождение: " + "; ".join(item["problems"])
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{item['case']}`",
                    _md_cell(_case_input_from_result(item)),
                    _md_cell(expected),
                    _md_cell(item["actual"]["summary"]),
                    _md_cell(verdict),
                    _md_cell(item["why"]),
                ]
            )
            + " |"
        )
    lines += [
        "",
        "Fallback проверяется на отдельном экземпляре сервиса без файла меток: рабочий",
        "артефакт при этом не трогается. Обратная связь идёт после обычного запроса: сервер",
        "помнит `request_id` последних ответов в памяти процесса.",
        "",
        "У случаев с сырым телом (`invalid_json`, `wrong_content_type`, `body_too_large`)",
        "в колонке «Вход» указан размер и Content-Type, а не сами байты: 70 000 одинаковых",
        "символов ничего не объясняют. Ответ сервера в машиночитаемом файле приведён целиком.",
        "",
        "Эти случаи проверяют контракт, а не качество модели: метки в них не сверяются с",
        "истиной, потому что истины у произвольного текста нет. Качество alpha измерено в",
        "ЛР 10 на validation и остаётся верхней границей (см. `docs/lab10/README.md`).",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _case_input_from_result(item: Mapping[str, Any]) -> str:
    request = item["request"]
    if request.get("payload") is not None:
        return json.dumps(request["payload"], ensure_ascii=False)
    if request.get("raw_bytes") is not None:
        return f"<{request['raw_bytes']} байт, {request.get('content_type')}>"
    return f"{request['method']} {request['path']}"


def render_examples(run: Mapping[str, Any], path: Path) -> None:
    by_name = {item["case"]: item for item in run["cases"]}
    normal = by_name["normal"]
    failure = by_name["too_long"]
    lines = [
        "# Примеры запуска alpha 1.0",
        "",
        "Два ответа ниже — фактический вывод сервиса, а не переписанный вручную JSON.",
        "Полный набор запросов и ответов, включая ошибочные, лежит в",
        "`results/api_examples.json`; там же версии модели и отпечаток конфигурации.",
        "Ответы ниже приведены целиком. У запроса `too_long` тело не печатается: это",
        "900 слов и 4 500 символов, и оно не влияет на ответ; для случаев с сырым телом",
        "машиночитаемый файл хранит размер, SHA-256 и Content-Type. Между прогонами",
        "меняются `latency_ms`, `request_id` и `received_at` в ответах обратной связи.",
        "",
        "## Обычный запрос",
        "",
        "```json",
        json.dumps(normal["request"]["payload"], ensure_ascii=False, indent=2),
        "```",
        "",
        f"HTTP {normal['actual']['http_status']}, статус `{normal['actual']['status']}`:",
        "",
        "```json",
        json.dumps(normal["response"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Отказ: текст длиннее лимита",
        "",
        "Запрос: 900 слов и 4 500 символов вместо допустимых 4 000 (тело в отчёте не печатается).",
        "",
        "```json",
        json.dumps(failure["response"], ensure_ascii=False, indent=2),
        "```",
        "",
        "Отсутствие совпадений — не ошибка: на неизвестном языке сервис отвечает",
        "`200` и `status: no_matches`, а ошибка входа отвечает `4xx` и кодом в поле",
        "`error`. Случаи `unknown_language` и `empty` в `cases.md` показывают разницу.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_reports(config: Mapping[str, Any], run: Mapping[str, Any]) -> None:
    report_dir = path_of(config, "report_dir")
    report_dir.mkdir(parents=True, exist_ok=True)
    cases_path = report_dir / "cases_results.json"
    examples_path = report_dir / "api_examples.json"
    cases_path.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    examples = {
        "alpha_version": run["alpha_version"],
        "config_version": run["config_version"],
        "config_sha256": run["config_sha256"],
        "build_id": run.get("build_id"),
        "model_versions": run["model_versions"],
        "cases": [
            {
                "case": item["case"],
                "why": item["why"],
                "request": item["request"],
                "http_status": item["actual"]["http_status"],
                "response": item["response"],
            }
            for item in run["cases"]
        ],
    }
    examples_path.write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    render_cases(run, report_dir / "cases.md")
    render_examples(run, report_dir / "examples.md")

    feedback_record = run.get("feedback_example")
    if isinstance(feedback_record, Mapping):
        (report_dir / "feedback_example.jsonl").write_text(
            json.dumps(feedback_record, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )


# --- командная строка -----------------------------------------------------


def _print_error(error: AlphaError) -> int:
    print(json.dumps(_error_payload(error), ensure_ascii=False, indent=2), file=sys.stderr)
    return 3 if error.http_status >= 500 else 2


def command_build(config_path: str) -> int:
    try:
        config = load_config(config_path)
        report = build_from_config(config)
    except AlphaError as error:
        return _print_error(error)
    print(f"карточек: {report['catalogue_rows']}")
    print(f"словарь: {report['vocabulary_size']} признаков, манифест совпал: {report['manifest'].get('match')}")
    print(f"индекс: {report['artefacts']['index']['path']} ({report['artefacts']['index']['bytes']} байт)")
    print(f"метки: {report['artefacts']['labels']['path']} ({report['artefacts']['labels']['bytes']} байт)")
    print(f"конфигурация: {config['config_version']}, sha256 {config['config_sha256'][:12]}…")
    print(f"отчёт: {config['paths']['build_report']}")
    return 0


def command_predict(config_path: str, payload: Mapping[str, Any]) -> int:
    try:
        config = load_config(config_path)
        service = AlphaService.from_files(config)
        status, body = service.predict(payload)
    except AlphaError as error:
        return _print_error(error)
    print(json.dumps(body, ensure_ascii=False, indent=2))
    return 0 if status == 200 else 2


def command_serve(config_path: str, host: str | None, port: int | None) -> int:
    try:
        config = load_config(config_path)
    except AlphaError as error:
        return _print_error(error)
    app = create_app(config=config)
    uvicorn.run(
        app,
        host=host or config["server"]["host"],
        port=int(port if port is not None else config["server"]["port"]),
        log_level="info",
    )
    return 0


def command_check(config_path: str, *, write: bool) -> int:
    try:
        config = load_config(config_path)
        run = run_cases(config)
        if write:
            write_reports(config, run)
    except AlphaError as error:
        return _print_error(error)
    for item in run["cases"]:
        mark = "ок" if item["passed"] else "нет"
        print(f"{mark:>3}  {item['case']:<24} {item['actual']['summary']}")
        for problem in item["problems"]:
            print(f"      {problem}")
    summary = run["summary"]
    print(f"итог: {summary['passed']} из {summary['total']} случаев совпали")
    if write:
        print(f"отчёты: {config['paths']['report_dir']}")
    return 0 if not summary["failed"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="путь к конфигурации")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("build", help="обучить модель на train и сохранить артефакт")

    predict = sub.add_parser("predict", help="один запрос без сервера")
    source = predict.add_mutually_exclusive_group(required=True)
    source.add_argument("--json", help="запрос как JSON-строка")
    source.add_argument("--file", help="файл с объектом или списком; берётся первый объект")
    source.add_argument("--query", help="короткий запрос: description без JSON")

    serve = sub.add_parser("serve", help="локальный HTTP-сервер")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)

    sub.add_parser("check", help="прогнать набор сложных случаев без записи отчётов")
    sub.add_parser("examples", help="прогнать случаи и обновить отчёты")

    args = parser.parse_args(argv)
    if args.command == "build":
        return command_build(args.config)
    if args.command == "predict":
        if args.query is not None:
            return command_predict(args.config, {"description": args.query})
        try:
            if args.file:
                examples = read_examples(args.file)
                if not examples:
                    print("ошибка запроса: файл не содержит ни одного объекта", file=sys.stderr)
                    return 2
                payload = examples[0]
            else:
                payload = json.loads(args.json)
        except (json.JSONDecodeError, AlphaError) as error:
            print(f"ошибка запроса: {error}", file=sys.stderr)
            return 2
        if not isinstance(payload, dict):
            print("ошибка запроса: нужен JSON-объект", file=sys.stderr)
            return 2
        return command_predict(args.config, payload)
    if args.command == "serve":
        return command_serve(args.config, args.host, args.port)
    if args.command == "check":
        return command_check(args.config, write=False)
    if args.command == "examples":
        return command_check(args.config, write=True)
    parser.error("неизвестная команда")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
