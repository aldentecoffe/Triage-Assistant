"""Тесты HTTP-контракта ЛР 12: новые поля, очередь и три маршрута."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix, vstack

from alpha_core import AlphaError, AlphaService, FeedbackLog
from alpha_api import create_app

NORMAL_TEXT = (
    "После обновления интеграции BSS с CRM карточка клиента не открывается, "
    "операторы не могут оформить заказ, API заказов отвечает ошибкой."
)
MIXED_TEXT = (
    "После ротации сертификат на шлюзе просрочен; tls_handshake_errors 264 шт/мин. "
    "Интеграция с внешней системой недоступна. CI-443164, узел host-kzn116."
)
REQUEST = {"description": NORMAL_TEXT, "monitoring_source": "Prometheus", "region": "Краснодар"}
REVIEW_REASON = "правило причины согласуется с текстом, правку принимаю"


def predict(client, payload=None) -> dict:
    response = client.post("/predict", json=payload or REQUEST)
    assert response.status_code == 200, response.text
    return response.json()


def new_override(client, *, proposed=None, actor="sre_demo", role="on_call_engineer") -> dict:
    body = predict(client)
    response = client.post(
        "/feedback",
        json={
            "request_id": body["request_id"],
            "action": "override",
            "proposed": proposed or {"root_cause": "change"},
            "note": "в тексте сказано «после обновления интеграции»",
            "actor": actor,
            "actor_role": role,
            "incident_id": "I900001",
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def approve(client, item_id: str, *, actor="manager_demo", role="incident_manager", reason=REVIEW_REASON, action="approve"):
    return client.post(
        f"/review/{item_id}",
        json={"action": action, "actor": actor, "actor_role": role, "reason": reason},
    )


# --- /predict -------------------------------------------------------------


def test_predict_exposes_knowledge_routing_and_review(alpha_client):
    body = predict(alpha_client)
    assert body["contract_version"] == "1.1"
    assert body["knowledge"]["version"] == "1.0"
    assert len(body["knowledge"]["digest"]) == 64
    assert body["knowledge"]["admissibility"]["checked"] >= 1
    assert body["knowledge"]["admissibility"]["filtered"] == 0
    assert body["knowledge"]["authority"]["root_cause"]["authority"] == "advisory"
    assert body["routing"]["released"] is True
    assert body["routing"]["assignee_role"] == "on_call_engineer"
    assert body["routing"]["hold_reasons"] == []
    assert body["review"]["priority"] == "normal"
    assert body["review"]["priority"] == "normal"
    assert body["review"]["approver_roles"] == ["incident_manager"]
    assert body["review"]["submitter_roles"] == ["on_call_engineer", "l2_support"]
    assert body["similar_incidents"]
    for item in body["similar_incidents"]:
        assert item["source"]["dataset"] == "catalogue:train"
        assert item["source"]["admitted_by"]
    assert body["service"]["votes"]
    assert abs(sum(vote["support"] for vote in body["service"]["votes"]) - 1.0) < 1e-6
    assert body["root_cause"]["source"] == "classifier"


def test_predict_is_deterministic_in_new_fields(alpha_client):
    first = predict(alpha_client)
    second = predict(alpha_client)
    assert first["request_id"] != second["request_id"]
    for key in ("severity", "service", "root_cause", "routing", "review", "review_reasons"):
        assert first[key] == second[key], key


def test_predict_with_split_vote_is_held(alpha_client, alpha_config):
    config = copy.deepcopy(alpha_config)
    config["review"]["service_support_threshold"] = 1.0
    service = AlphaService.from_files(config)
    app = create_app(config=config, service=service)
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        body = predict(client, {"description": MIXED_TEXT})
    assert body["service"]["requires_review"] is True
    assert "service_split_vote" in body["review_reasons"]
    assert body["routing"]["released"] is False
    assert body["routing"]["group"] is None
    assert body["routing"]["assignee_role"] == "incident_manager"
    assert [rule["rule_id"] for rule in body["routing"]["hold_reasons"]] == ["K-HOLD-4"]
    assert body["review"]["priority"] == "blocking"
    assert body["knowledge"]["authority"]["service"]["measured"]["f1_macro"] > 0


def test_any_hold_clears_the_group(alpha_client):
    """Удержание по K-HOLD-3 тоже убирает группу, а не только по K-HOLD-4."""
    body = predict(
        alpha_client,
        {"description": "Сервис отвечает медленнее обычного, метрики показывают рост задержки без ошибок."},
    )
    assert "severity_from_classifier" in body["review_reasons"]
    assert body["routing"]["released"] is False
    assert body["routing"]["group"] is None
    assert [rule["rule_id"] for rule in body["routing"]["hold_reasons"]] == ["K-HOLD-3"]


def test_review_block_has_no_constant_required_flag(alpha_client):
    body = predict(alpha_client)
    assert "required" not in body["review"]
    assert body["review"]["priority"] in {"normal", "blocking"}


# --- допуск на запросе ----------------------------------------------------


def poisoned_service(
    base: AlphaService, knowledge, tmp_path: Path, *, only_poison: bool = False
) -> tuple[AlphaService, str]:
    """Сервис с «отравленной» карточкой: её текст и есть запрос, сходство 1,0.

    Текст склеен из двух карточек train: сам запрос не совпадает ни с одной
    карточкой целиком, поэтому отравленная карточка действительно первая, а не
    делит первое место с копиями того же текста.
    """
    text = " ".join(str(card["description"]) for card in base.index["cards"][:2])
    row = base._vectorizer.transform([text])  # noqa: SLF001 - проверка допуска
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
    if only_poison:
        cards = [poisoned]
        matrix = csr_matrix(row)
    else:
        cards = list(base.index["cards"]) + [poisoned]
        matrix = vstack([base.index["matrix"], row])
    feedback = FeedbackLog(tmp_path / "feedback.jsonl", 10, knowledge=knowledge)
    service = AlphaService(
        base.config,
        {**base.index, "cards": cards, "matrix": matrix},
        base.labels,
        feedback,
        manifest_check=base.manifest_check,
        knowledge=knowledge,
        index_sha256="probe",
    )
    return service, text


def test_restricted_card_is_filtered_from_answer(alpha_service, knowledge_layer, tmp_path):
    from fastapi.testclient import TestClient

    service, text = poisoned_service(alpha_service, knowledge_layer, tmp_path)
    app = create_app(config=service.config, service=service)
    with TestClient(app) as client:
        body = predict(client, {"description": text})
    shown = [item["incident_id"] for item in body["similar_incidents"]]
    assert "I999999" not in shown
    assert body["knowledge"]["admissibility"]["filtered"] == 1
    assert body["knowledge"]["admissibility"]["checked"] >= 1
    assert body["status"] == "ok"
    assert shown


def test_all_cards_filtered_gives_no_matches(alpha_service, knowledge_layer, tmp_path):
    from fastapi.testclient import TestClient

    service, text = poisoned_service(alpha_service, knowledge_layer, tmp_path, only_poison=True)
    app = create_app(config=service.config, service=service)
    with TestClient(app) as client:
        body = predict(client, {"description": text})
    assert body["status"] == "no_matches"
    assert body["similar_incidents"] == []
    assert "catalogue_filtered" in body["review_reasons"]
    assert body["routing"]["assignee_role"] == "incident_manager"
    assert body["routing"]["released"] is False
    assert {rule["rule_id"] for rule in body["routing"]["hold_reasons"]} == {"K-HOLD-1", "K-HOLD-5"}


# --- /feedback ------------------------------------------------------------


def test_override_creates_pending_item(alpha_client):
    body = new_override(alpha_client, proposed={"root_cause": "change"})
    assert body["status"] == "pending_review"
    assert body["item_id"].startswith("rv_")
    assert body["model_updated"] is False
    assert body["data_version_changed"] is False
    assert body["record"]["status"] == "pending_review"
    assert body["record"]["knowledge"]["version"] == "1.0"


def test_escalation_creates_pending_item(alpha_client):
    body = predict(alpha_client)
    response = alpha_client.post(
        "/feedback",
        json={
            "request_id": body["request_id"],
            "action": "escalate",
            "actor": "sre_demo",
            "actor_role": "on_call_engineer",
            "incident_id": "I900002",
            "note": "нужен разбор: похожая карточка описывает другую причину",
        },
    )
    assert response.status_code == 200
    assert response.json()["status"] == "pending_review"
    assert response.json()["item_id"].startswith("rv_")


def test_accept_is_recorded_without_queue(alpha_client):
    body = predict(alpha_client)
    response = alpha_client.post("/feedback", json={"request_id": body["request_id"], "action": "accept"})
    assert response.status_code == 200
    assert response.json()["status"] == "recorded"
    assert response.json()["item_id"] is None


def test_override_without_actor_is_refused(alpha_client):
    body = predict(alpha_client)
    response = alpha_client.post(
        "/feedback",
        json={"request_id": body["request_id"], "action": "override", "proposed": {"service": "billing"}},
    )
    assert response.status_code == 422
    assert response.json()["error"] == "actor_required"


def test_override_without_proposed_is_refused(alpha_client):
    body = predict(alpha_client)
    response = alpha_client.post(
        "/feedback",
        json={"request_id": body["request_id"], "action": "override", "actor": "sre_demo", "actor_role": "on_call_engineer"},
    )
    assert response.status_code == 422
    assert response.json()["error"] == "proposed_required"


def test_proposed_on_accept_is_refused(alpha_client):
    body = predict(alpha_client)
    response = alpha_client.post(
        "/feedback",
        json={
            "request_id": body["request_id"],
            "action": "accept",
            "proposed": {"service": "billing"},
        },
    )
    assert response.status_code == 422
    assert response.json()["error"] == "proposed_not_allowed"


def test_feedback_rejects_extra_field(alpha_client):
    response = alpha_client.post(
        "/feedback",
        json={"request_id": "x", "action": "accept", "role": "incident_manager"},
    )
    assert response.status_code == 422
    assert response.json()["error"] == "unexpected_field"


def test_feedback_note_with_secret_is_refused(alpha_client):
    body = predict(alpha_client)
    response = alpha_client.post(
        "/feedback",
        json={"request_id": body["request_id"], "action": "accept", "note": "api_key: 12345"},
    )
    assert response.status_code == 422
    assert response.json()["error"] == "note_looks_like_secret"


# --- /review --------------------------------------------------------------


def test_queue_lists_pending_item(alpha_client):
    item = new_override(alpha_client)
    response = alpha_client.get("/review/queue")
    assert response.status_code == 200
    body = response.json()
    assert body["state"] == "pending_review"
    assert body["patch_target_version"] == "1.2"
    assert [item_["item_id"] for item_ in body["items"]] == [item["item_id"]]
    assert body["items"][0]["action"] == "override"
    assert body["items"][0]["actor_role"] == "on_call_engineer"


@pytest.mark.parametrize("limit", [0, 501, -1])
def test_queue_limit_is_bounded(alpha_client, limit):
    response = alpha_client.get(f"/review/queue?limit={limit}")
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_limit"


def test_queue_limit_must_be_integer(alpha_client):
    response = alpha_client.get("/review/queue?limit=abc")
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_limit"


def test_queue_is_empty_after_decision(alpha_client):
    item = new_override(alpha_client)
    approve(alpha_client, item["item_id"])
    assert alpha_client.get("/review/queue").json()["count"] == 0


def test_review_item_route_returns_history(alpha_client):
    item = new_override(alpha_client)
    approve(alpha_client, item["item_id"])
    response = alpha_client.get(f"/review/{item['item_id']}")
    assert response.status_code == 200
    body = response.json()
    assert body["item"]["state"] == "approved"
    assert body["item"]["review"]["actor"] == "manager_demo"
    assert body["applied_to_dataset"] is False


def test_wrong_role_cannot_approve(alpha_client):
    item = new_override(alpha_client)
    response = approve(alpha_client, item["item_id"], role="on_call_engineer")
    assert response.status_code == 403
    assert response.json()["error"] == "review_role_forbidden"


def test_author_cannot_approve_with_manager_role(alpha_client):
    item = new_override(alpha_client)
    response = approve(alpha_client, item["item_id"], actor="sre_demo")
    assert response.status_code == 403
    assert response.json()["error"] == "review_self_approval"


def test_short_reason_is_refused(alpha_client):
    item = new_override(alpha_client)
    response = approve(alpha_client, item["item_id"], reason="ок")
    assert response.status_code == 422
    assert response.json()["error"] == "review_reason_required"


def test_missing_reason_is_refused(alpha_client):
    item = new_override(alpha_client)
    response = alpha_client.post(
        f"/review/{item['item_id']}",
        json={"action": "approve", "actor": "manager_demo", "actor_role": "incident_manager"},
    )
    assert response.status_code == 422
    assert response.json()["error"] == "review_reason_required"


def test_missing_role_is_refused(alpha_client):
    item = new_override(alpha_client)
    response = alpha_client.post(
        f"/review/{item['item_id']}",
        json={"action": "approve", "actor": "manager_demo", "reason": REVIEW_REASON},
    )
    assert response.status_code == 422
    assert response.json()["error"] == "actor_required"


def test_approve_and_repeat_are_idempotent(alpha_client):
    item = new_override(alpha_client)
    first = approve(alpha_client, item["item_id"])
    assert first.status_code == 200
    assert first.json()["item"]["state"] == "approved"
    assert first.json()["idempotent"] is False
    second = approve(alpha_client, item["item_id"])
    assert second.status_code == 200
    assert second.json()["idempotent"] is True


def test_reject_after_approve_is_conflict(alpha_client):
    item = new_override(alpha_client)
    approve(alpha_client, item["item_id"])
    response = approve(
        alpha_client,
        item["item_id"],
        actor="manager_demo2",
        action="reject",
        reason="передумали после разбора инцидента",
    )
    assert response.status_code == 409
    assert response.json()["error"] == "review_transition_forbidden"


def test_unknown_item_is_not_found(alpha_client):
    response = alpha_client.get("/review/rv_000000000000")
    assert response.status_code == 404
    assert response.json()["error"] == "review_not_found"


def test_review_post_requires_json_content_type(alpha_client):
    response = alpha_client.post("/review/rv_000000000000", content="text", headers={"content-type": "text/plain"})
    assert response.status_code == 415
    assert response.json()["error"] == "unsupported_media_type"


def test_review_rejects_extra_field(alpha_client):
    item = new_override(alpha_client)
    response = alpha_client.post(
        f"/review/{item['item_id']}",
        json={"action": "approve", "actor": "m", "actor_role": "incident_manager", "reason": REVIEW_REASON, "x": 1},
    )
    assert response.status_code == 422
    assert response.json()["error"] == "unexpected_field"


# --- модель и данные не меняются -----------------------------------------


def test_approval_does_not_change_predictions(alpha_client, alpha_service):
    before = predict(alpha_client)
    item = new_override(alpha_client)
    approve(alpha_client, item["item_id"])
    after = predict(alpha_client)
    for key in ("severity", "service", "root_cause", "routing", "review", "knowledge"):
        assert before[key] == after[key], key
    health = alpha_service.health()
    assert health["build_id"] == alpha_service.index["build_id"]
    assert health["knowledge"]["digest"] == alpha_service.knowledge.digest
    assert health["review"]["counts"]["approved"] >= 1


def test_patch_uses_approved_item(alpha_client, alpha_service, tmp_path):
    item = new_override(alpha_client)
    approve(alpha_client, item["item_id"])
    patch = alpha_service.feedback.store.export_patch(tmp_path / "patch.json")
    assert patch["applied"] is False
    assert patch["counts"]["entries"] == 1
    entry = patch["entries"][0]
    assert entry["incident_id"] == "I900001"
    assert entry["to"] == "change"
    assert entry["approved_by"] == "manager_demo"
    assert entry["knowledge_version"] == "1.0"


def test_journal_separates_feedback_and_review(alpha_client, alpha_config):
    item = new_override(alpha_client)
    approve(alpha_client, item["item_id"])
    feedback_lines = Path(alpha_config["paths"]["feedback_log"]).read_text(encoding="utf-8").strip().splitlines()
    review_path = Path(alpha_config["paths"]["feedback_log"]).parent / "review_events.jsonl"
    review_lines = review_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(feedback_lines) == 1
    assert len(review_lines) == 1
    feedback_record = json.loads(feedback_lines[0])
    review_record = json.loads(review_lines[0])
    assert feedback_record["kind"] == "feedback"
    assert review_record["kind"] == "review"
    assert review_record["to_state"] == "approved"
    assert feedback_record["item_id"] == review_record["item_id"]


# --- служебные маршруты ---------------------------------------------------


def test_health_reports_knowledge_and_queue(alpha_client):
    response = alpha_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["contract_version"] == "1.1"
    assert body["knowledge"]["counts"]["hold_rules"] == 5
    assert set(body["review"]["counts"]) == {"recorded", "pending_review", "approved", "rejected"}
    assert body["review"]["roles"]["approvers"] == ["incident_manager"]


def test_index_lists_new_endpoints(alpha_client):
    body = alpha_client.get("/").json()
    assert body["contract_version"] == "1.1"
    assert any("/review" in endpoint for endpoint in body["endpoints"])
    assert body["knowledge"]["version"] == "1.0"


# --- границы контракта ----------------------------------------------------


def test_escalate_with_proposed_is_refused(alpha_client):
    body = predict(alpha_client)
    response = alpha_client.post(
        "/feedback",
        json={
            "request_id": body["request_id"],
            "action": "escalate",
            "proposed": {"service": "billing"},
            "actor": "sre_demo",
            "actor_role": "on_call_engineer",
        },
    )
    assert response.status_code == 422
    assert response.json()["error"] == "proposed_not_allowed"


@pytest.mark.parametrize("value", ["42", "i900001", "I" + "1" * 13, "", "I 900001"])
def test_feedback_rejects_invalid_incident_id(alpha_client, value):
    body = predict(alpha_client)
    response = alpha_client.post(
        "/feedback",
        json={
            "request_id": body["request_id"],
            "action": "escalate",
            "actor": "sre_demo",
            "actor_role": "on_call_engineer",
            "incident_id": value,
        },
    )
    assert response.status_code == 422
    assert response.json()["error"] == "incident_id_invalid"


def test_feedback_incident_id_must_be_string(alpha_client):
    body = predict(alpha_client)
    response = alpha_client.post(
        "/feedback",
        json={
            "request_id": body["request_id"],
            "action": "escalate",
            "actor": "sre_demo",
            "actor_role": "on_call_engineer",
            "incident_id": 42,
        },
    )
    assert response.status_code == 422
    assert response.json()["error"] == "field_must_be_string"


def test_review_route_rejects_broken_json(alpha_client):
    response = alpha_client.post(
        "/review/rv_000000000000", content="{oops", headers={"content-type": "application/json"}
    )
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_json"


def test_review_route_names_missing_action(alpha_client):
    response = alpha_client.post("/review/rv_000000000000", json={})
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_action"


def test_review_route_rejects_list_body(alpha_client):
    response = alpha_client.post("/review/rv_000000000000", json=[1, 2])
    assert response.status_code == 400
    assert response.json()["error"] == "object_required"


def test_review_route_rejects_non_string_actor(alpha_client):
    response = alpha_client.post(
        "/review/rv_000000000000",
        json={"action": "approve", "actor": 5, "actor_role": "incident_manager", "reason": REVIEW_REASON},
    )
    assert response.status_code == 422
    assert response.json()["error"] == "field_must_be_string"


@pytest.mark.parametrize("limit", [True, "5", 2.5])
def test_queue_limit_is_checked_by_type(alpha_service, limit):
    with pytest.raises(AlphaError) as caught:
        alpha_service.review_queue(limit)
    assert caught.value.code == "invalid_limit"


@pytest.mark.parametrize("path", ["/review", "/review/"])
def test_review_route_requires_item_id_in_path(alpha_client, path):
    decision = {"action": "approve", "actor": "m", "actor_role": "incident_manager", "reason": REVIEW_REASON}
    for response in (alpha_client.get(path), alpha_client.post(path, json=decision)):
        assert response.status_code == 404
        assert response.json()["error"] == "not_found"


# --- отказные пути: нет артефакта и битый журнал --------------------------


def test_review_routes_declare_missing_artefact(alpha_config):
    from fastapi.testclient import TestClient

    config = copy.deepcopy(alpha_config)
    absent = Path(config["paths"]["index_artefact"]).with_name("absent_index.joblib")
    config["paths"]["index_artefact"] = str(absent)
    client = TestClient(create_app(config=config))
    decision = {"action": "approve", "actor": "m", "actor_role": "incident_manager", "reason": REVIEW_REASON}
    for response in (
        client.get("/review/queue"),
        client.get("/review/rv_000000000000"),
        client.post("/review/rv_000000000000", json=decision),
    ):
        assert response.status_code == 503
        assert response.json()["error"] == "artefact_unavailable"


@pytest.fixture()
def corrupt_journal_client(alpha_config):
    from fastapi.testclient import TestClient

    path = Path(alpha_config["paths"]["feedback_log"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{ломано\n", encoding="utf-8")
    app = create_app(config=alpha_config)
    with TestClient(app) as client:
        yield client


def test_corrupt_journal_is_declared_on_review_routes(corrupt_journal_client):
    queue = corrupt_journal_client.get("/review/queue")
    assert queue.status_code == 503
    assert queue.json()["error"] == "review_store_corrupt"
    item = corrupt_journal_client.get("/review/rv_000000000000")
    assert item.status_code == 503
    assert item.json()["error"] == "review_store_corrupt"
    # Ответ на запрос строится независимо от журнала: триаж обязан работать.
    assert predict(corrupt_journal_client)["status"] in {"ok", "no_matches", "fallback"}


def test_health_declares_corrupt_journal(corrupt_journal_client):
    response = corrupt_journal_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["review"]["counts"] is None
    assert body["review"]["error"]["code"] == "review_store_corrupt"


def test_approved_escalation_lands_in_disputed(alpha_client, alpha_service, tmp_path):
    body = predict(alpha_client)
    response = alpha_client.post(
        "/feedback",
        json={
            "request_id": body["request_id"],
            "action": "escalate",
            "actor": "sre_demo",
            "actor_role": "on_call_engineer",
            "incident_id": "I900002",
            "note": "похожая карточка описывает другую причину, нужен разбор",
        },
    )
    item_id = response.json()["item_id"]
    assert approve(alpha_client, item_id).status_code == 200
    patch = alpha_service.feedback.store.export_patch(tmp_path / "patch.json")
    assert patch["entries"] == []
    assert patch["counts"] == {"approved_items": 1, "entries": 0, "disputed": 1, "skipped": 0}
    assert patch["disputed"][0]["incident_id"] == "I900002"
    assert patch["disputed"][0]["item_id"] == item_id
