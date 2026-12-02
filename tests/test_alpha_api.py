"""Тесты HTTP-слоя alpha: контракт, коды ошибок, журнал и отчёты."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import alpha_api
from alpha_api import (
    CASES,
    FALLBACK_CASE,
    Case,
    command_check,
    create_app,
    execute_case,
    main,
    run_cases,
    run_feedback_cases,
    write_reports,
)
from alpha_core import AlphaService

from incident_taxonomy import ROOT_CAUSES, SERVICES, SEVERITIES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAIN_CASES = [case for case in CASES if case.target == "main"]
NORMAL_TEXT = (
    "После обновления интеграции BSS с CRM карточка клиента не открывается, "
    "операторы не могут оформить заказ на подключение тарифа, API заказов "
    "отвечает ошибкой."
)
JSON_HEADERS = {"content-type": "application/json"}


def _cli_env() -> dict[str, str]:
    """Окружение дочернего процесса CLI с явной кодировкой вывода.

    Без PYTHONIOENCODING дочерний Python на русской Windows печатает в cp1251,
    и родитель падает на декодировании UTF-8: тест зависел бы от локали машины.
    """
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


@pytest.mark.parametrize("case", MAIN_CASES, ids=[case.name for case in MAIN_CASES])
def test_main_case_matches_contract(case, alpha_client):
    result = execute_case(alpha_client, case)
    assert result["passed"], result["problems"]


def test_fallback_case_matches_contract(alpha_config):
    service = AlphaService.from_files(alpha_config, ignore_labels=True)
    app = create_app(config=alpha_config, service=service)
    with TestClient(app) as client:
        result = execute_case(client, FALLBACK_CASE)
    assert result["passed"], result["problems"]


def test_feedback_sequence_matches_contract(alpha_client):
    service = alpha_client.app.state.alpha
    results = run_feedback_cases(alpha_client, service)
    assert all(item["passed"] for item in results), [
        (item["case"], item["problems"]) for item in results if not item["passed"]
    ]


def test_case_set_covers_required_inputs():
    names = {case.name for case in CASES}
    required = {
        "normal",
        "english_phrase",
        "unknown_language",
        "empty",
        "too_long",
        "too_short",
        "bad_type",
        "array_body",
        "unexpected_field",
        "invalid_json",
        "wrong_content_type",
        "body_too_large",
        "unknown_path",
    }
    assert required <= names
    assert FALLBACK_CASE.name == "fallback"


def test_health_endpoint(alpha_client):
    response = alpha_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["labels"]["available"] is True
    assert body["index"]["cards"] == 3600
    assert body["manifest"]["match"] is True
    assert body["model_versions"]["prompt_template"] is None


def test_root_endpoint_lists_endpoints(alpha_client):
    body = alpha_client.get("/").json()
    assert "POST /predict" in body["endpoints"]
    assert body["alpha_version"] == "1.0"


def test_predict_response_fields(alpha_client):
    response = alpha_client.post("/predict", json={"description": NORMAL_TEXT})
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json; charset=utf-8"
    body = response.json()
    assert body["status"] == "ok"
    assert body["severity"]["label"] in SEVERITIES
    assert body["service"]["label"] in SERVICES
    assert body["root_cause"]["label"] in ROOT_CAUSES
    assert body["human_decision_required"] is True
    assert body["catalogue_policy"] == "demo_allowed_only"
    assert isinstance(body["similar_incidents"], list)
    assert body["model_versions"]["alpha"] == "1.0"
    assert body["model_versions"]["prompt_template"] is None
    assert body["latency_ms"] >= 0


def test_missing_artefact_returns_503(alpha_config, tmp_path):
    config = copy.deepcopy(alpha_config)
    config["paths"]["index_artefact"] = str(tmp_path / "missing.joblib")
    app = create_app(config=config)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["error"] == "artefact_unavailable"
        response = client.post("/predict", json={"description": NORMAL_TEXT})
        assert response.status_code == 503
        assert response.json()["error"] == "artefact_unavailable"


def test_empty_json_object(alpha_client):
    response = alpha_client.post("/predict", json={})
    assert response.status_code == 422
    assert response.headers["content-type"] == "application/json; charset=utf-8"
    assert response.json()["error"] == "description_required"


def test_missing_body(alpha_client):
    response = alpha_client.post(
        "/predict", content=b"", headers={"content-type": "application/json"}
    )
    assert response.status_code == 400
    assert response.json()["error"] == "object_required"


def test_wrong_title_type(alpha_client):
    response = alpha_client.post("/predict", json={"description": NORMAL_TEXT, "title": 7})
    assert response.status_code == 422
    assert response.json()["error"] == "field_must_be_string"


def test_null_description(alpha_client):
    response = alpha_client.post("/predict", json={"description": None})
    assert response.status_code == 422
    assert response.json()["error"] == "field_must_be_string"


def test_unexpected_feedback_field(alpha_client):
    response = alpha_client.post(
        "/feedback", json={"request_id": "x", "action": "accept", "extra": 1}
    )
    assert response.status_code == 422
    assert response.json()["error"] == "unexpected_field"


def test_feedback_without_json_content_type(alpha_client):
    response = alpha_client.post("/feedback", content=b"{}")
    assert response.status_code == 415
    assert response.json()["error"] == "unsupported_media_type"


def test_feedback_without_request_id(alpha_client):
    response = alpha_client.post("/feedback", json={"action": "accept"})
    assert response.status_code == 422
    assert response.json()["error"] == "request_id_required"


def test_feedback_without_action(alpha_client):
    response = alpha_client.post("/feedback", json={"request_id": "0" * 32})
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_action"


def test_wrong_method(alpha_client):
    response = alpha_client.get("/predict")
    assert response.status_code == 405
    assert response.json()["error"] == "method_not_allowed"
    assert "POST" in response.headers.get("allow", "")


def test_predict_accepts_title_and_passthrough(alpha_client):
    response = alpha_client.post(
        "/predict",
        json={
            "title": "Не открывается карточка клиента",
            "description": NORMAL_TEXT,
            "monitoring_source": "Prometheus",
            "region": "Краснодар",
        },
    )
    body = response.json()
    assert body["input"]["title_used"] is True
    assert body["input"]["monitoring_source"] == "Prometheus"
    assert body["input"]["region"] == "Краснодар"


@pytest.fixture(scope="module")
def alpha_run(alpha_setup):
    return run_cases(alpha_setup["config"])


FEEDBACK_CASE_COUNT = 8
REVIEW_CASE_COUNT = 8


def test_run_cases_all_pass(alpha_run):
    summary = alpha_run["summary"]
    assert summary["failed"] == []
    assert summary["total"] == len(CASES) + 1 + FEEDBACK_CASE_COUNT + REVIEW_CASE_COUNT
    assert summary["passed"] == summary["total"]


def test_write_reports(alpha_run, alpha_setup, tmp_path):
    config = copy.deepcopy(alpha_setup["config"])
    config["paths"]["report_dir"] = str(tmp_path / "reports")
    write_reports(config, alpha_run)
    reports = tmp_path / "reports"
    cases = json.loads((reports / "cases_results.json").read_text(encoding="utf-8"))
    examples = json.loads((reports / "api_examples.json").read_text(encoding="utf-8"))
    assert cases["summary"]["failed"] == []
    assert len(cases["cases"]) == alpha_run["summary"]["total"]
    assert {item["case"] for item in examples["cases"]} == {item["case"] for item in alpha_run["cases"]}
    assert examples["model_versions"]["prompt_template"] is None

    cases_md = (reports / "cases.md").read_text(encoding="utf-8")
    for item in CASES:
        assert f"`{item.name}`" in cases_md
    assert "совпало" in cases_md
    assert "nan" not in cases_md.lower()

    examples_md = (reports / "examples.md").read_text(encoding="utf-8")
    assert '"status": "ok"' in examples_md
    assert "too_long" in examples_md

    feedback = (reports / "feedback_example.jsonl").read_text(encoding="utf-8").strip()
    record = json.loads(feedback)
    assert record["action"] == "override"
    assert record["status"] == "pending_review"
    assert record["proposed"] == {"severity": "P3"}
    assert "request_hash" in record
    assert "тариф" not in feedback


def test_committed_reports_are_current():
    report_dir = PROJECT_ROOT / "docs/lab11/results"
    cases = json.loads((report_dir / "cases_results.json").read_text(encoding="utf-8"))
    assert cases["summary"]["failed"] == []
    assert cases["summary"]["total"] == len(CASES) + 1 + FEEDBACK_CASE_COUNT + REVIEW_CASE_COUNT
    expected = {case.name for case in MAIN_CASES} | {
        "fallback",
        "feedback_override",
        "feedback_override_without_actor",
        "feedback_override_without_proposed",
        "feedback_proposed_on_accept",
        "feedback_unknown_id",
        "feedback_invalid_action",
        "feedback_invalid_label",
        "feedback_bad_incident_id",
        "review_queue_pending",
        "review_wrong_role",
        "review_self_approval",
        "review_reason_too_short",
        "review_approve",
        "review_idempotent",
        "review_transition_forbidden",
        "review_unknown_item",
    }
    assert {item["case"] for item in cases["cases"]} == expected
    # Отпечаток конфигурации считается по тексту с переводами строк LF:
    # иначе один и тот же файл даёт разный хеш на Windows и в Linux.
    config_bytes = (PROJECT_ROOT / "config/alpha.json").read_bytes().replace(b"\r\n", b"\n")
    assert cases["config_sha256"] == hashlib.sha256(config_bytes).hexdigest()

    build = json.loads((report_dir / "build_report.json").read_text(encoding="utf-8"))
    assert build["manifest"]["match"] is True
    assert build["dataset_version"] == "1.1"
    assert build["catalogue_rows"] == 3600
    assert cases["build_id"] == build["build_id"]


def test_check_does_not_write_reports(alpha_setup, tmp_path, capsys):
    raw = copy.deepcopy(alpha_setup["raw"])
    raw["paths"]["report_dir"] = str(tmp_path / "reports")
    raw["paths"]["feedback_log"] = str(tmp_path / "feedback.jsonl")
    config_path = tmp_path / "alpha.json"
    config_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

    code = command_check(str(config_path), write=False)
    assert code == 0
    assert not (tmp_path / "reports").exists()
    assert not (tmp_path / "feedback.jsonl").exists()
    assert "31 из 31" in capsys.readouterr().out


def test_run_cases_uses_temporary_feedback_log(alpha_run, alpha_setup):
    configured = Path(alpha_setup["config"]["paths"]["feedback_log"])
    assert not configured.exists()
    assert alpha_run["feedback_example"]["action"] == "override"


def test_cli_build_and_predict_in_new_process(alpha_setup, tmp_path):
    raw = copy.deepcopy(alpha_setup["raw"])
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(alpha_setup["manifest_path"].read_bytes())
    raw["paths"] = {
        "train_csv": alpha_setup["raw"]["paths"]["train_csv"],
        "manifest": str(manifest),
        "index_artefact": str(tmp_path / "index.joblib"),
        "labels_artefact": str(tmp_path / "labels.joblib"),
        "feedback_log": str(tmp_path / "feedback.jsonl"),
        "build_report": str(tmp_path / "results" / "build_report.json"),
        "report_dir": str(tmp_path / "results"),
    }
    config_path = tmp_path / "alpha.json"
    config_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

    build = subprocess.run(
        [sys.executable, "src/alpha_api.py", "--config", str(config_path), "build"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_cli_env(),
    )
    assert build.returncode == 0, build.stdout + build.stderr
    assert "манифест совпал: True" in build.stdout

    request = json.dumps({"description": NORMAL_TEXT}, ensure_ascii=False)
    predict = subprocess.run(
        [sys.executable, "src/alpha_api.py", "--config", str(config_path), "predict", "--json", request],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_cli_env(),
    )
    assert predict.returncode == 0, predict.stdout + predict.stderr
    body = json.loads(predict.stdout)
    assert body["status"] == "ok"
    assert body["severity"]["basis"] == "impact_phrase"

    short = subprocess.run(
        [
            sys.executable,
            "src/alpha_api.py",
            "--config",
            str(config_path),
            "predict",
            "--query",
            NORMAL_TEXT,
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_cli_env(),
    )
    assert short.returncode == 0, short.stdout + short.stderr
    assert json.loads(short.stdout)["status"] == "ok"

    failing = subprocess.run(
        [
            sys.executable,
            "src/alpha_api.py",
            "--config",
            str(config_path),
            "predict",
            "--json",
            '{"description": ""}',
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_cli_env(),
    )
    assert failing.returncode == 2
    assert "description_required" in failing.stderr


# --- тела, которые не являются JSON-объектом ------------------------------


@pytest.mark.parametrize("raw", [b"null", b'"text"', b"123", b"true", b"[]"])
def test_predict_non_object_body(alpha_client, raw):
    response = alpha_client.post("/predict", content=raw, headers=JSON_HEADERS)
    assert response.status_code == 400
    assert response.json()["error"] == "object_required"


def test_predict_whitespace_body_is_invalid_json(alpha_client):
    response = alpha_client.post("/predict", content=b"   ", headers=JSON_HEADERS)
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_json"


def test_feedback_empty_body(alpha_client):
    response = alpha_client.post("/feedback", content=b"", headers=JSON_HEADERS)
    assert response.status_code == 400
    assert response.json()["error"] == "object_required"


@pytest.mark.parametrize(
    "raw",
    [
        b'{"description": NaN}',
        json.dumps({"description": NORMAL_TEXT}, ensure_ascii=False).encode("utf-8")[:-1]
        + b', "region": Infinity}',
        json.dumps({"description": NORMAL_TEXT}, ensure_ascii=False).encode("utf-8")[:-1]
        + b', "title": -Infinity}',
    ],
)
def test_predict_non_finite_numbers_are_not_strings(alpha_client, raw):
    # json.loads пропускает NaN и Infinity, хотя это не JSON. Контракт требует
    # строку в этих полях, поэтому ответ — 422, а не 200 и не 500.
    response = alpha_client.post("/predict", content=raw, headers=JSON_HEADERS)
    assert response.status_code == 422
    assert response.json()["error"] == "field_must_be_string"


# --- Content-Type ---------------------------------------------------------


@pytest.mark.parametrize(
    "content_type",
    ["application/json; charset=utf-8", "Application/JSON", "application/json;charset=UTF-8"],
)
def test_predict_accepts_json_content_type_variants(alpha_client, content_type):
    response = alpha_client.post(
        "/predict",
        content=json.dumps({"description": NORMAL_TEXT}, ensure_ascii=False).encode("utf-8"),
        headers={"content-type": content_type},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json; charset=utf-8"


def test_predict_rejects_missing_content_type(alpha_client):
    response = alpha_client.post(
        "/predict",
        content=json.dumps({"description": NORMAL_TEXT}, ensure_ascii=False).encode("utf-8"),
    )
    assert response.status_code == 415
    assert response.json()["error"] == "unsupported_media_type"


def test_predict_rejects_json_sequence_content_type(alpha_client):
    # application/json-seq — не JSON-объект, а последовательность; подстрока
    # «application/json» не должна считаться достаточной.
    response = alpha_client.post(
        "/predict",
        content=json.dumps({"description": NORMAL_TEXT}, ensure_ascii=False).encode("utf-8"),
        headers={"content-type": "application/json-seq"},
    )
    assert response.status_code == 415
    assert response.json()["error"] == "unsupported_media_type"


# --- предельные длины на уровне HTTP --------------------------------------


def _text_exact(length: int) -> str:
    """Текст ровно заданной длины из слова «сервис» и хвоста (см. test_alpha_core)."""
    base = ["сервис"] * (length // 7)
    used = 7 * len(base) - 1 if base else 0
    tail = length - used - 1
    assert tail >= 1
    return " ".join(base + ["я" * tail])


def test_predict_accepts_exactly_max_chars(alpha_client):
    response = alpha_client.post("/predict", json={"description": _text_exact(4000)})
    assert response.status_code == 200
    assert response.json()["input"]["char_len"] == 4000


def test_predict_rejects_one_char_over_max(alpha_client):
    response = alpha_client.post("/predict", json={"description": _text_exact(4001)})
    assert response.status_code == 413
    assert response.json()["error"] == "too_long"


def test_predict_word_limit_boundary(alpha_client):
    enough = alpha_client.post("/predict", json={"description": "a b c d e"})
    assert enough.status_code == 200
    short = alpha_client.post("/predict", json={"description": "a b c d"})
    assert short.status_code == 422
    assert short.json()["error"] == "too_short"


def test_predict_title_limit_boundary(alpha_client):
    at_limit = alpha_client.post("/predict", json={"description": NORMAL_TEXT, "title": "я" * 300})
    assert at_limit.status_code == 200
    over = alpha_client.post("/predict", json={"description": NORMAL_TEXT, "title": "я" * 301})
    assert over.status_code == 413
    assert over.json()["error"] == "title_too_long"


@pytest.mark.parametrize("blank", ["   ", "\t\n", "\u00a0"])
def test_predict_blank_description(alpha_client, blank):
    response = alpha_client.post("/predict", json={"description": blank})
    assert response.status_code == 422
    assert response.json()["error"] == "description_required"


def test_predict_extra_field_with_null_value(alpha_client):
    response = alpha_client.post("/predict", json={"description": NORMAL_TEXT, "priority": None})
    assert response.status_code == 422
    assert response.json()["error"] == "unexpected_field"


# --- тело ошибки и методы -------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "expected_status", "expected_error"),
    [
        ({"description": "сбой " * 900}, 413, "too_long"),
        ({"description": "сеть упала"}, 422, "too_short"),
        ({"description": 42}, 422, "field_must_be_string"),
        ({"description": NORMAL_TEXT, "priority": 1}, 422, "unexpected_field"),
    ],
)
def test_error_body_has_contract_fields(alpha_client, payload, expected_status, expected_error):
    response = alpha_client.post("/predict", json=payload)
    body = response.json()
    assert response.status_code == expected_status
    assert set(body) == {"status", "error", "message", "request_id"}
    assert body["status"] == "error"
    assert body["error"] == expected_error
    assert body["message"]
    assert len(body["request_id"]) == 32
    int(body["request_id"], 16)


@pytest.mark.parametrize(
    ("method", "path"),
    [("get", "/feedback"), ("post", "/health"), ("put", "/predict"), ("delete", "/predict")],
)
def test_wrong_method_on_known_path(alpha_client, method, path):
    response = getattr(alpha_client, method)(path)
    assert response.status_code == 405
    assert response.json()["error"] == "method_not_allowed"


def test_unknown_path_with_post(alpha_client):
    response = alpha_client.post("/search", json={"description": NORMAL_TEXT})
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"
    assert len(response.json()["request_id"]) == 32


def test_docs_and_openapi_are_available(alpha_client):
    assert alpha_client.get("/docs").status_code == 200
    schema = alpha_client.get("/openapi.json").json()
    assert {"/", "/health", "/predict", "/feedback"} <= set(schema["paths"])


def test_root_without_artefact_has_no_versions(alpha_config, tmp_path):
    config = copy.deepcopy(alpha_config)
    config["paths"]["index_artefact"] = str(tmp_path / "missing.joblib")
    app = create_app(config=config)
    with TestClient(app) as client:
        body = client.get("/").json()
    assert body["model_versions"] is None
    assert "POST /predict" in body["endpoints"]


# --- обратная связь через HTTP --------------------------------------------


def test_feedback_repeated_request_id_is_appended(alpha_client, alpha_config):
    token = alpha_client.post("/predict", json={"description": NORMAL_TEXT}).json()["request_id"]
    first = alpha_client.post(
        "/feedback", json={"request_id": token, "action": "accept", "note": "первый"}
    )
    second = alpha_client.post(
        "/feedback",
        json={
            "request_id": token,
            "action": "override",
            "proposed": {"severity": "P4"},
            "note": "второй",
            "actor": "sre_demo",
            "actor_role": "on_call_engineer",
        },
    )
    assert first.status_code == 200 and second.status_code == 200
    assert first.json()["status"] == "recorded"
    assert second.json()["status"] == "pending_review"
    lines = Path(alpha_config["paths"]["feedback_log"]).read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    records = [json.loads(line) for line in lines]
    assert records[0]["request_hash"] == records[1]["request_hash"]
    assert [record["action"] for record in records] == ["accept", "override"]


def test_feedback_note_limit_boundary(alpha_client):
    token = alpha_client.post("/predict", json={"description": NORMAL_TEXT}).json()["request_id"]
    at_limit = alpha_client.post(
        "/feedback", json={"request_id": token, "action": "accept", "note": "я" * 500}
    )
    assert at_limit.status_code == 200
    over = alpha_client.post(
        "/feedback", json={"request_id": token, "action": "accept", "note": "я" * 501}
    )
    assert over.status_code == 422
    assert over.json()["error"] == "note_too_long"


def test_feedback_proposed_wrong_type_is_rejected(alpha_client):
    token = alpha_client.post("/predict", json={"description": NORMAL_TEXT}).json()["request_id"]
    response = alpha_client.post(
        "/feedback", json={"request_id": token, "action": "override", "proposed": []}
    )
    assert response.status_code == 422
    body = response.json()
    assert body["status"] == "error"
    assert body["error"] == "invalid_proposed"


def test_feedback_proposed_value_wrong_type(alpha_client):
    token = alpha_client.post("/predict", json={"description": NORMAL_TEXT}).json()["request_id"]
    response = alpha_client.post(
        "/feedback",
        json={"request_id": token, "action": "override", "proposed": {"severity": 42}},
    )
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_proposed"


def test_feedback_note_wrong_type(alpha_client):
    token = alpha_client.post("/predict", json={"description": NORMAL_TEXT}).json()["request_id"]
    response = alpha_client.post(
        "/feedback", json={"request_id": token, "action": "reject", "note": 42}
    )
    assert response.status_code == 422
    assert response.json()["error"] == "note_must_be_string"


def test_early_error_responses_have_charset(alpha_client):
    wrong_type = alpha_client.post(
        "/predict", content=b"{}", headers={"content-type": "text/plain"}
    )
    assert wrong_type.status_code == 415
    assert wrong_type.headers["content-type"] == "application/json; charset=utf-8"
    too_large = alpha_client.post(
        "/predict", content=b"x" * 70000, headers={"content-type": "application/json"}
    )
    assert too_large.status_code == 413
    assert too_large.headers["content-type"] == "application/json; charset=utf-8"


# --- разбор случаев и отчёты ----------------------------------------------


def test_execute_case_reports_mismatch(alpha_client):
    case = Case(
        name="намеренно неверное ожидание",
        why="проверка того, что расхождение видно в отчёте",
        method="GET",
        path="/unknown",
        expect_status=200,
        expect_error="not_found",
    )
    result = execute_case(alpha_client, case)
    assert result["passed"] is False
    assert len(result["problems"]) == 1
    assert "HTTP 404" in result["problems"][0]
    assert "ожидался 200" in result["problems"][0]


def test_write_reports_without_feedback_log(alpha_run, alpha_setup, tmp_path):
    config = copy.deepcopy(alpha_setup["config"])
    config["paths"]["report_dir"] = str(tmp_path / "reports")
    config["paths"]["feedback_log"] = str(tmp_path / "no-feedback.jsonl")
    run = dict(alpha_run)
    run["feedback_example"] = None
    write_reports(config, run)
    reports = tmp_path / "reports"
    assert (reports / "cases.md").exists()
    assert (reports / "api_examples.json").exists()
    assert not (reports / "feedback_example.jsonl").exists()


def test_command_check_returns_one_when_case_fails(alpha_setup, monkeypatch, capsys):
    stub = {
        "cases": [
            {
                "case": "broken",
                "passed": False,
                "problems": ["HTTP 500, ожидался 200"],
                "actual": {"summary": "HTTP 500"},
            }
        ],
        "summary": {"total": 1, "passed": 0, "failed": ["broken"]},
    }
    monkeypatch.setattr(alpha_api, "run_cases", lambda config: stub)
    code = command_check(alpha_setup["config_path"], write=False)
    out = capsys.readouterr().out
    assert code == 1
    assert "нет" in out
    assert "итог: 0 из 1" in out


# --- командная строка без сервера -----------------------------------------


def test_cli_predict_rejects_non_object_json(alpha_setup, capsys):
    code = main(["--config", str(alpha_setup["config_path"]), "predict", "--json", "[1]"])
    assert code == 2
    assert "нужен JSON-объект" in capsys.readouterr().err


def test_cli_predict_reads_first_item_from_file(alpha_setup, tmp_path, capsys):
    path = tmp_path / "examples.json"
    path.write_text(
        json.dumps([{"description": NORMAL_TEXT}, {"description": "сеть упала"}], ensure_ascii=False),
        encoding="utf-8",
    )
    code = main(["--config", str(alpha_setup["config_path"]), "predict", "--file", str(path)])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ok"


def test_cli_predict_rejects_empty_file_list(alpha_setup, tmp_path):
    path = tmp_path / "examples.json"
    path.write_text("[]", encoding="utf-8")
    assert main(["--config", str(alpha_setup["config_path"]), "predict", "--file", str(path)]) == 2
