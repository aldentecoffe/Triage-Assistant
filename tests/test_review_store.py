"""Тесты журнала и очереди рассмотрения ЛР 12."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from review_store import ReviewError, ReviewStore, item_id_for, validate_incident_id


@pytest.fixture()
def store(tmp_path, knowledge_layer) -> ReviewStore:
    return ReviewStore(
        tmp_path / "feedback.jsonl",
        tmp_path / "review_events.jsonl",
        policy=knowledge_layer.review_policy(),
    )


def feedback(**overrides) -> dict:
    payload = {
        "request_id": "a" * 32,
        "action": "accept",
        "request_hash": "hash",
        "prediction": {"severity": "P2", "service": "billing", "root_cause": "change"},
        "model_versions": {"alpha": "1.0"},
        "knowledge_version": "1.0",
        "knowledge": {"version": "1.0", "digest": "d" * 64},
        "latency_ms": 1.5,
    }
    payload.update(overrides)
    return payload


def pending(store: ReviewStore, **overrides) -> dict:
    payload = {
        "action": "override",
        "proposed": {"root_cause": "software"},
        "actor": "sre_demo",
        "actor_role": "on_call_engineer",
        "incident_id": "I900001",
    }
    payload.update(overrides)
    return store.record_feedback(feedback(**payload))


def approve(store: ReviewStore, item_id: str, **overrides) -> dict:
    payload = {
        "action": "approve",
        "actor": "manager_demo",
        "actor_role": "incident_manager",
        "reason": "правило причины согласуется с текстом",
    }
    payload.update(overrides)
    return store.decide(item_id, **payload)[0]


# --- запись событий -------------------------------------------------------


def test_recorded_action_has_no_queue_item(store, tmp_path):
    event = store.record_feedback(feedback(action="accept"))
    assert event["status"] == "recorded"
    assert event["item_id"] is None
    assert event["kind"] == "feedback"
    assert event["record_version"] == "2.0"
    assert event["model_updated"] is False
    assert event["data_version_changed"] is False
    assert store.items(state="pending_review") == []
    assert len((tmp_path / "feedback.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_override_needs_author(store):
    with pytest.raises(ReviewError) as caught:
        store.record_feedback(feedback(action="override", proposed={"root_cause": "change"}))
    assert caught.value.code == "actor_required"
    assert caught.value.http_status == 422


def test_override_role_must_be_submitter(store):
    with pytest.raises(ReviewError) as caught:
        store.record_feedback(
            feedback(action="override", proposed={"root_cause": "change"}, actor="x", actor_role="incident_manager")
        )
    assert caught.value.code == "role_forbidden"
    assert caught.value.http_status == 403


def test_escalation_needs_author(store):
    with pytest.raises(ReviewError) as caught:
        store.record_feedback(feedback(action="escalate"))
    assert caught.value.code == "actor_required"


def test_unknown_action_is_rejected(store):
    with pytest.raises(ReviewError) as caught:
        store.record_feedback(feedback(action="approve"))
    assert caught.value.code == "invalid_action"


def test_recorded_action_defaults_to_engineer_role(store):
    event = store.record_feedback(feedback(action="reject"))
    assert event["status"] == "recorded"
    assert event["actor_role"] == "on_call_engineer"
    assert event["actor"] == "anonymous"


def test_recorded_action_with_unknown_role_is_rejected(store):
    with pytest.raises(ReviewError) as caught:
        store.record_feedback(feedback(action="accept", actor="x", actor_role="cto"))
    assert caught.value.code == "role_forbidden"


@pytest.mark.parametrize("value", ["I900001", "INC0012345", "I-000123"])
def test_incident_id_formats_are_accepted(value):
    assert validate_incident_id(value) == value


@pytest.mark.parametrize("value", ["42", "i900001", "I", "", "I 900001"])
def test_incident_id_formats_are_rejected(value):
    with pytest.raises(ReviewError) as caught:
        validate_incident_id(value)
    assert caught.value.code == "incident_id_invalid"


def test_incident_id_is_optional():
    assert validate_incident_id(None) is None


def test_item_id_is_derived_from_event(store, knowledge_layer):
    first = pending(store, request_id="b" * 32)
    second = pending(store, request_id="b" * 32)
    assert first["item_id"] == second["item_id"]
    expected = item_id_for(
        "b" * 32,
        "override",
        {"root_cause": "software"},
        knowledge_layer.version,
        incident_id="I900001",
        actor="sre_demo",
    )
    assert first["item_id"] == expected
    assert first["item_id"].startswith("rv_")
    assert len(first["item_id"]) == 15


def test_different_proposal_gives_different_item(tmp_path, knowledge_layer):
    store = ReviewStore(tmp_path / "feedback.jsonl", policy=knowledge_layer.review_policy())
    first = pending(store, request_id="c" * 32, proposed={"root_cause": "change"})
    second = pending(store, request_id="c" * 32, proposed={"root_cause": "software"})
    assert first["item_id"] != second["item_id"]


# --- очередь --------------------------------------------------------------


def test_queue_contains_only_pending(store):
    pending(store)
    store.record_feedback(feedback(action="accept", request_id="d" * 32))
    queue = store.items(state="pending_review")
    assert len(queue) == 1
    assert queue[0]["state"] == "pending_review"
    assert queue[0]["proposed"] == {"root_cause": "software"}
    assert queue[0]["incident_id"] == "I900001"


def test_queue_limit_keeps_latest(store):
    for index in range(3):
        pending(store, request_id=f"{index}" * 32)
    assert len(store.items(limit=2)) == 2
    assert [item["request_id"] for item in store.items(limit=1)] == ["2" * 32]


def test_queue_is_empty_without_files(tmp_path, knowledge_layer):
    store = ReviewStore(tmp_path / "absent.jsonl", policy=knowledge_layer.review_policy())
    assert store.items() == []
    assert store.counts() == {"recorded": 0, "pending_review": 0, "approved": 0, "rejected": 0}


def test_legacy_lab11_record_is_read_as_recorded(tmp_path, knowledge_layer):
    path = tmp_path / "feedback.jsonl"
    path.write_text(
        json.dumps(
            {
                "request_id": "e" * 32,
                "received_at": "2026-12-01T10:00:00Z",
                "request_hash": "hash",
                "prediction": {"severity": "P2", "service": None, "root_cause": None},
                "decision": {"action": "accept", "proposed": None, "note": None},
                "model_versions": {"alpha": "1.0"},
                "latency_ms": 1.0,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    store = ReviewStore(path, policy=knowledge_layer.review_policy())
    items = store.items()
    assert len(items) == 1
    assert items[0]["state"] == "recorded"
    assert items[0]["record_version"] == "1.0"
    assert items[0]["item_id"] is None


def test_corrupt_journal_is_declared(tmp_path, knowledge_layer):
    path = tmp_path / "feedback.jsonl"
    path.write_text("{сломано\n", encoding="utf-8")
    store = ReviewStore(path, policy=knowledge_layer.review_policy())
    with pytest.raises(ReviewError) as caught:
        store.items()
    assert caught.value.code == "review_store_corrupt"
    assert caught.value.http_status == 503


def test_unknown_item_is_not_found(store):
    with pytest.raises(ReviewError) as caught:
        store.item("rv_000000000000")
    assert caught.value.code == "review_not_found"
    assert caught.value.http_status == 404


# --- решения --------------------------------------------------------------


def test_decision_role_must_be_approver(store):
    item = pending(store)
    with pytest.raises(ReviewError) as caught:
        store.decide(item["item_id"], action="approve", actor="x", actor_role="on_call_engineer", reason="согласен")
    assert caught.value.code == "review_role_forbidden"


def test_decision_reason_is_required(store):
    item = pending(store)
    with pytest.raises(ReviewError) as caught:
        store.decide(item["item_id"], action="approve", actor="m", actor_role="incident_manager", reason="  ок  ")
    assert caught.value.code == "review_reason_required"


def test_decision_reason_length_is_bounded(store):
    item = pending(store)
    with pytest.raises(ReviewError) as caught:
        store.decide(item["item_id"], action="approve", actor="m", actor_role="incident_manager", reason="я" * 501)
    assert caught.value.code == "review_reason_too_long"


def test_decision_action_must_be_approve_or_reject(store):
    item = pending(store)
    with pytest.raises(ReviewError) as caught:
        store.decide(item["item_id"], action="accept", actor="m", actor_role="incident_manager", reason="согласен")
    assert caught.value.code == "review_action_invalid"


def test_author_cannot_approve_own_item(store):
    item = pending(store)
    with pytest.raises(ReviewError) as caught:
        store.decide(
            item["item_id"],
            action="approve",
            actor="sre_demo",
            actor_role="incident_manager",
            reason="сам себя утверждаю",
        )
    assert caught.value.code == "review_self_approval"
    assert caught.value.http_status == 403


def test_self_approval_can_be_allowed_by_policy(tmp_path, knowledge_layer):
    policy = knowledge_layer.review_policy()
    policy["self_approval"] = True
    store = ReviewStore(tmp_path / "feedback.jsonl", policy=policy)
    item = pending(store)
    approved = approve(store, item["item_id"], actor="sre_demo")
    assert approved["state"] == "approved"


def test_approve_closes_item_and_appends_event(store):
    item = pending(store)
    approved = approve(store, item["item_id"])
    assert approved["state"] == "approved"
    assert approved["review"]["action"] == "approve"
    assert approved["review"]["actor"] == "manager_demo"
    events = store.review_events()
    assert len(events) == 1
    assert events[0]["from_state"] == "pending_review"
    assert events[0]["to_state"] == "approved"
    assert events[0]["applied_to_dataset"] is False
    assert store.items(state="pending_review") == []


def test_reject_closes_item(store):
    item = pending(store)
    rejected = approve(store, item["item_id"], action="reject", reason="метка не подтверждается текстом")
    assert rejected["state"] == "rejected"


def test_repeated_decision_is_idempotent(store):
    item = pending(store)
    approve(store, item["item_id"])
    again, idempotent = store.decide(
        item["item_id"],
        action="approve",
        actor="manager_demo",
        actor_role="incident_manager",
        reason="правило причины согласуется с текстом",
    )
    assert idempotent is True
    assert again["state"] == "approved"
    assert len(store.review_events()) == 1


def test_opposite_decision_on_closed_item_is_forbidden(store):
    item = pending(store)
    approve(store, item["item_id"])
    with pytest.raises(ReviewError) as caught:
        store.decide(
            item["item_id"],
            action="reject",
            actor="manager_demo2",
            actor_role="incident_manager",
            reason="передумали после разбора",
        )
    assert caught.value.code == "review_transition_forbidden"
    assert caught.value.http_status == 409


def test_decision_on_recorded_item_is_forbidden(store):
    event = store.record_feedback(feedback(action="accept"))
    # У записанного решения нет item_id; проверяем через подделку очереди.
    assert event["item_id"] is None
    with pytest.raises(ReviewError) as caught:
        store.decide("rv_000000000000", action="approve", actor="m", actor_role="incident_manager", reason="согласен")
    assert caught.value.code == "review_not_found"


def test_state_survives_new_store_instance(store, tmp_path, knowledge_layer):
    item = pending(store)
    approve(store, item["item_id"])
    reopened = ReviewStore(
        tmp_path / "feedback.jsonl",
        tmp_path / "review_events.jsonl",
        policy=knowledge_layer.review_policy(),
    )
    assert reopened.counts()["approved"] == 1
    assert reopened.items(state="pending_review") == []
    assert reopened.item(item["item_id"])["state"] == "approved"


# --- выпуск изменений -----------------------------------------------------


def test_patch_contains_approved_override(store, tmp_path):
    item = pending(store)
    approve(store, item["item_id"])
    patch = store.export_patch(tmp_path / "patch.json")
    assert patch["applied"] is False
    assert patch["target_dataset_version"] == "1.2"
    assert patch["parent_dataset_version"] == "1.1"
    assert patch["counts"] == {"approved_items": 1, "entries": 1, "disputed": 0, "skipped": 0}
    entry = patch["entries"][0]
    assert entry["incident_id"] == "I900001"
    assert entry["field"] == "root_cause"
    assert entry["from"] == "change"
    assert entry["to"] == "software"
    assert len(patch["patch_sha256"]) == 64
    assert json.loads((tmp_path / "patch.json").read_text(encoding="utf-8"))["patch_sha256"] == patch["patch_sha256"]


def test_patch_skips_item_without_object_id(store, tmp_path):
    item = pending(store, incident_id=None)
    approve(store, item["item_id"])
    patch = store.export_patch(tmp_path / "patch.json")
    assert patch["entries"] == []
    assert patch["skipped"] == [{"item_id": item["item_id"], "reason": "no_object_id"}]


def test_patch_marks_disputed_escalation(store, tmp_path):
    store.record_feedback(
        feedback(
            action="escalate",
            actor="sre_demo",
            actor_role="on_call_engineer",
            incident_id="I900002",
            request_id="f" * 32,
        )
    )
    item = store.items(state="pending_review")[0]
    approve(store, item["item_id"], reason="спорную карточку исключить из обучения")
    patch = store.export_patch(tmp_path / "patch.json")
    assert patch["entries"] == []
    assert patch["disputed"][0]["incident_id"] == "I900002"
    assert patch["disputed"][0]["approved_by"] == "manager_demo"


def test_patch_lists_only_approved_items(store, tmp_path):
    pending(store)
    patch = store.export_patch(tmp_path / "patch.json")
    assert patch["counts"]["approved_items"] == 0
    assert patch["entries"] == []


def test_patch_reports_conflicting_edits(store, tmp_path):
    """Две правки одного поля одной карточки не попадают в патч двумя строками."""
    first = pending(store, request_id="1" * 32, proposed={"root_cause": "software"}, incident_id="I900010")
    second = pending(store, request_id="2" * 32, proposed={"root_cause": "network"}, incident_id="I900010")
    approve(store, first["item_id"])
    approve(store, second["item_id"])
    patch = store.export_patch(tmp_path / "patch.json")
    assert patch["entries"] == []
    assert patch["conflicts"][0]["field"] == "root_cause"
    assert patch["conflicts"][0]["values"] == ["network", "software"]
    assert {item["reason"] for item in patch["skipped"]} == {"conflicting_edits"}
    assert patch["counts"]["entries"] == 0


def test_patch_keeps_non_conflicting_edits(store, tmp_path):
    first = pending(store, request_id="3" * 32, proposed={"root_cause": "software"}, incident_id="I900011")
    second = pending(store, request_id="4" * 32, proposed={"service": "ims"}, incident_id="I900011")
    approve(store, first["item_id"])
    approve(store, second["item_id"])
    patch = store.export_patch(tmp_path / "patch.json")
    assert len(patch["entries"]) == 2
    assert patch["conflicts"] == []


def test_escalation_without_object_id_is_skipped(store, tmp_path):
    store.record_feedback(
        feedback(action="escalate", actor="sre_demo", actor_role="on_call_engineer", request_id="9" * 32)
    )
    item = store.items(state="pending_review")[0]
    approve(store, item["item_id"], reason="спорную карточку исключить из обучения")
    patch = store.export_patch(tmp_path / "patch.json")
    assert patch["disputed"] == []
    assert patch["skipped"] == [{"item_id": item["item_id"], "reason": "no_object_id"}]


def test_patch_parent_version_comes_from_dataset(tmp_path, knowledge_layer):
    store = ReviewStore(
        tmp_path / "feedback.jsonl",
        policy=knowledge_layer.review_policy(),
        parent_version="1.3",
    )
    item = pending(store)
    approve(store, item["item_id"])
    patch = store.export_patch(tmp_path / "patch.json")
    assert patch["parent_dataset_version"] == "1.3"


def test_items_limit_must_be_positive(store):
    with pytest.raises(ReviewError) as caught:
        store.items(limit=0)
    assert caught.value.code == "invalid_limit"
    with pytest.raises(ReviewError):
        store.items(limit=-1)


def test_concurrent_decisions_produce_one_event(store):
    item = pending(store)
    results: list[Exception | None] = []

    def worker() -> None:
        try:
            store.decide(
                item["item_id"],
                action="approve",
                actor="manager_demo",
                actor_role="incident_manager",
                reason="правило причины согласуется с текстом",
            )
            results.append(None)
        except Exception as error:  # noqa: BLE001 - тест должен увидеть любую ошибку
            results.append(error)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(store.review_events()) == 1
    assert store.item(item["item_id"])["state"] == "approved"
    errors = [error for error in results if error is not None]
    assert all(getattr(error, "code", "") == "review_transition_forbidden" for error in errors)


def test_journal_hash_is_recorded(store, tmp_path):
    pending(store)
    approve(store, store.items()[0]["item_id"])
    patch = store.export_patch(tmp_path / "patch.json")
    assert len(patch["source_journal_sha256"]) == 64


def test_export_without_journal_file(tmp_path, knowledge_layer):
    store = ReviewStore(tmp_path / "absent.jsonl", policy=knowledge_layer.review_policy())
    patch = store.export_patch(tmp_path / "patch.json")
    assert patch["source_journal_sha256"] is None
    assert patch["entries"] == []


def test_patch_skips_correction_that_matches_prediction(store, tmp_path):
    item = pending(store, request_id="8" * 32, proposed={"root_cause": "change"})
    approve(store, item["item_id"])
    patch = store.export_patch(tmp_path / "patch.json")
    assert patch["entries"] == []
    assert patch["skipped"] == [{"item_id": item["item_id"], "reason": "no_change"}]
    assert patch["counts"] == {"approved_items": 1, "entries": 0, "disputed": 0, "skipped": 1}


def test_patch_separates_entries_disputed_and_skipped(store, tmp_path):
    changed = pending(store, request_id="1" * 32, incident_id="I900001", proposed={"root_cause": "software"})
    approve(store, changed["item_id"])
    same = pending(store, request_id="2" * 32, incident_id="I900002", proposed={"root_cause": "change"})
    approve(store, same["item_id"])
    without_object = pending(store, request_id="3" * 32, incident_id=None, proposed={"root_cause": "software"})
    approve(store, without_object["item_id"])
    store.record_feedback(
        feedback(
            action="escalate",
            actor="sre_demo",
            actor_role="on_call_engineer",
            incident_id="I900004",
            request_id="4" * 32,
        )
    )
    escalation = store.items(state="pending_review")[0]
    approve(store, escalation["item_id"], reason="спорную карточку исключить из обучения")

    patch = store.export_patch(tmp_path / "patch.json")
    assert patch["counts"] == {"approved_items": 4, "entries": 1, "disputed": 1, "skipped": 2}
    entry = patch["entries"][0]
    assert (entry["incident_id"], entry["field"], entry["from"], entry["to"]) == (
        "I900001",
        "root_cause",
        "change",
        "software",
    )
    assert entry["knowledge_version"] == "1.0"
    assert patch["disputed"][0]["incident_id"] == "I900004"
    assert patch["disputed"][0]["request_id"] == "4" * 32
    reasons = sorted(item["reason"] for item in patch["skipped"])
    assert reasons == ["no_change", "no_object_id"]
    assert patch["applied"] is False


def test_patch_sha256_covers_every_field_but_itself(store, tmp_path):
    item = pending(store, request_id="5" * 32)
    approve(store, item["item_id"])
    patch = store.export_patch(tmp_path / "patch.json")
    without = {key: value for key, value in patch.items() if key != "patch_sha256"}
    assert patch["patch_sha256"] == _digest_check(without)


def _digest_check(payload):
    import hashlib

    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- устойчивость ---------------------------------------------------------


def test_concurrent_records_are_not_lost(store, tmp_path):
    failures: list[Exception] = []

    def worker(index: int) -> None:
        try:
            store.record_feedback(feedback(action="accept", request_id=f"{index:032d}"))
        except Exception as error:  # noqa: BLE001 - тест должен увидеть любую ошибку
            failures.append(error)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert failures == []
    lines = (tmp_path / "feedback.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 20
    assert len(store.items()) == 20


def test_unknown_request_id_is_not_checked_by_store(store):
    """Привязку к памятке проверяет FeedbackLog: журнал хранит только события."""
    event = store.record_feedback(feedback(action="accept", request_id="не-выдавался"))
    assert event["request_id"] == "не-выдавался"


def test_review_events_file_is_separate(store, tmp_path):
    item = pending(store)
    approve(store, item["item_id"])
    assert (tmp_path / "feedback.jsonl").exists()
    assert (tmp_path / "review_events.jsonl").exists()
    assert Path(tmp_path / "review_events.jsonl").read_text(encoding="utf-8").count("review") == 3


# --- свёртка: повторы, пустые строки, старый формат -----------------------


def test_repeated_identical_override_folds_into_one_item(store, tmp_path):
    first = pending(store, request_id="b" * 32)
    second = pending(store, request_id="b" * 32)
    assert first["item_id"] == second["item_id"]
    items = store.items()
    assert len(items) == 1
    assert items[0]["state"] == "pending_review"
    # Первое событие — оригинал предложения; повторная подача его не переписывает.
    assert items[0]["received_at"] == first["received_at"]
    assert len((tmp_path / "feedback.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert store.counts()["pending_review"] == 1


def test_retargeted_override_cannot_mutate_approved_item(store, tmp_path):
    """Повторная подача с другим объектом и автором — это другой элемент."""
    item = pending(store, incident_id="I900001", actor="sre_demo")
    approve(store, item["item_id"])
    other = pending(store, incident_id="I900002", actor="someone_else")
    assert other["item_id"] != item["item_id"]
    approved_item = store.item(item["item_id"])
    assert approved_item["state"] == "approved"
    assert approved_item["incident_id"] == "I900001"
    assert approved_item["actor"] == "sre_demo"
    patch = store.export_patch(tmp_path / "patch.json")
    assert [entry["incident_id"] for entry in patch["entries"]] == ["I900001"]


def test_blank_lines_in_journal_are_skipped(store, tmp_path):
    pending(store, request_id="c" * 32)
    with (tmp_path / "feedback.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("\n")
        handle.write("   \n")
    assert len(store.items()) == 1
    assert store.counts()["pending_review"] == 1


def test_legacy_and_current_records_fold_together(tmp_path, knowledge_layer):
    legacy = {
        "request_id": "d" * 32,
        "received_at": "2026-12-01T10:00:00Z",
        "request_hash": "hash",
        "prediction": {"severity": "P2", "service": None, "root_cause": None},
        "decision": {"action": "accept", "proposed": None, "note": None},
        "model_versions": {"alpha": "1.0"},
        "latency_ms": 1.0,
    }
    path = tmp_path / "feedback.jsonl"
    path.write_text(json.dumps(legacy, ensure_ascii=False) + "\n", encoding="utf-8")
    store = ReviewStore(path, tmp_path / "review_events.jsonl", policy=knowledge_layer.review_policy())
    pending(store, request_id="e" * 32)
    items = store.items()
    assert [item["record_version"] for item in items] == ["1.0", "2.0"]
    assert items[0]["item_id"] is None
    assert items[1]["item_id"].startswith("rv_")
    assert store.counts() == {"recorded": 1, "pending_review": 1, "approved": 0, "rejected": 0}


def test_legacy_records_without_time_do_not_collapse(tmp_path, knowledge_layer):
    legacy = {
        "request_id": "f" * 32,
        "request_hash": "hash",
        "prediction": {"severity": "P2", "service": None, "root_cause": None},
        "decision": {"action": "accept", "proposed": None, "note": None},
        "model_versions": {"alpha": "1.0"},
        "latency_ms": 1.0,
    }
    path = tmp_path / "feedback.jsonl"
    path.write_text((json.dumps(legacy, ensure_ascii=False) + "\n") * 2, encoding="utf-8")
    store = ReviewStore(path, policy=knowledge_layer.review_policy())
    assert len(store.items()) == 2
    assert store.counts()["recorded"] == 2


def test_review_event_for_unknown_item_is_ignored(store, tmp_path):
    orphan = {"kind": "review", "item_id": "rv_missing00000", "action": "approve", "to_state": "approved"}
    (tmp_path / "review_events.jsonl").write_text(json.dumps(orphan) + "\n", encoding="utf-8")
    item = pending(store, request_id="a" * 32)
    assert store.item(item["item_id"])["state"] == "pending_review"
    assert store.counts() == {"recorded": 0, "pending_review": 1, "approved": 0, "rejected": 0}


def test_decision_needs_non_empty_actor(store):
    item = pending(store, request_id="7" * 32)
    with pytest.raises(ReviewError) as caught:
        store.decide(item["item_id"], action="approve", actor="   ", actor_role="incident_manager", reason="достаточно длинная причина")
    assert caught.value.code == "actor_required"


# --- границы идентификатора объекта --------------------------------------


def test_incident_id_length_boundaries():
    assert validate_incident_id("I" + "0" * 12) == "I" + "0" * 12
    with pytest.raises(ReviewError):
        validate_incident_id("I" + "0" * 13)
    with pytest.raises(ReviewError):
        validate_incident_id("I" + "0" * 2)


def test_incident_id_rejects_surrounding_spaces():
    for value in (" I000123", "I000123 ", "I 000123"):
        with pytest.raises(ReviewError) as caught:
            validate_incident_id(value)
        assert caught.value.code == "incident_id_invalid"
