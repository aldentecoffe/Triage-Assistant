"""Тесты слоя знаний ЛР 12: схема, отпечатки и применение правил."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from knowledge_layer import (
    DEFAULT_KNOWLEDGE_PATH,
    KnowledgeError,
    KnowledgeLayer,
    canonical_sha256,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_PATH = PROJECT_ROOT / DEFAULT_KNOWLEDGE_PATH


@pytest.fixture()
def payload() -> dict:
    return json.loads(KNOWLEDGE_PATH.read_text(encoding="utf-8"))


def write_layer(tmp_path: Path, payload: dict, name: str = "knowledge.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def load_from(tmp_path: Path, payload: dict) -> KnowledgeLayer:
    return KnowledgeLayer.load(write_layer(tmp_path, payload))


# --- загрузка и отпечатки -------------------------------------------------


def test_default_layer_loads():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    assert layer.version == "1.0"
    assert layer.contract_version == "1.1"
    assert len(layer.digest) == 64
    assert layer.summary()["counts"]["services"] == 7
    assert layer.summary()["counts"]["admissibility_rules"] == 4


def test_digest_does_not_depend_on_line_endings(tmp_path):
    text = KNOWLEDGE_PATH.read_text(encoding="utf-8")
    lf = tmp_path / "lf.json"
    lf.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))
    crlf = tmp_path / "crlf.json"
    crlf.write_bytes(text.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"))
    assert KnowledgeLayer.load(lf).digest == KnowledgeLayer.load(crlf).digest


def test_missing_file_is_declared_error(tmp_path):
    with pytest.raises(KnowledgeError) as caught:
        KnowledgeLayer.load(tmp_path / "absent.json")
    assert caught.value.code == "knowledge_unavailable"
    assert caught.value.http_status == 503


def test_broken_json_is_corrupt(tmp_path):
    path = tmp_path / "knowledge.json"
    path.write_text("{не json", encoding="utf-8")
    with pytest.raises(KnowledgeError) as caught:
        KnowledgeLayer.load(path)
    assert caught.value.code == "knowledge_corrupt"


def test_root_must_be_object(tmp_path):
    path = tmp_path / "knowledge.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(KnowledgeError) as caught:
        KnowledgeLayer.load(path)
    assert caught.value.code == "knowledge_corrupt"


def test_secret_in_knowledge_is_rejected(tmp_path, payload):
    payload["note"] = "api_key: secret-value"
    path = write_layer(tmp_path, payload)
    with pytest.raises(KnowledgeError) as caught:
        KnowledgeLayer.load(path)
    assert caught.value.code == "knowledge_corrupt"
    assert "секрет" in caught.value.message


def test_unknown_section_is_rejected(tmp_path, payload):
    payload["extra"] = {}
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "неизвестные разделы" in caught.value.message


def test_missing_section_is_rejected(tmp_path, payload):
    payload.pop("hold_rules")
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "нет разделов" in caught.value.message


def test_version_mismatch_is_declared(tmp_path):
    with pytest.raises(KnowledgeError) as caught:
        KnowledgeLayer.load(KNOWLEDGE_PATH, expected_alpha="9.0")
    assert caught.value.code == "knowledge_mismatch"
    with pytest.raises(KnowledgeError) as caught:
        KnowledgeLayer.load(KNOWLEDGE_PATH, expected_dataset="9.9")
    assert caught.value.code == "knowledge_mismatch"


def test_digest_matches_canonical_sha_of_rules():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    rules = layer.describe()["admissibility"]
    assert layer.digest_block()["admissibility_sha256"] == canonical_sha256(rules)


# --- схема: допуск --------------------------------------------------------


def test_admissibility_rule_prefix(tmp_path, payload):
    payload["admissibility"][0]["rule_id"] = "X-1"
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "K-ADM-" in caught.value.message


def test_admissibility_duplicate_rule(tmp_path, payload):
    payload["admissibility"][1]["rule_id"] = payload["admissibility"][0]["rule_id"]
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "повторяется" in caught.value.message


def test_admissibility_unknown_field(tmp_path, payload):
    payload["admissibility"][0]["field"] = "created_at"
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "не проверяется" in caught.value.message


def test_admissibility_unknown_operator(tmp_path, payload):
    payload["admissibility"][0]["op"] = "regex"
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "операция" in caught.value.message


def test_admissibility_equals_needs_value(tmp_path, payload):
    payload["admissibility"][0].pop("value")
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "value" in caught.value.message


@pytest.mark.parametrize(
    ("index", "field", "op"),
    [
        (0, "description", "equals"),
        (1, "rights_status", "min_chars"),
        (2, "synthetic", "in_taxonomy"),
        (3, "description", "equals"),
    ],
)
def test_operator_and_field_must_match(tmp_path, payload, index, field, op):
    payload["admissibility"][index]["field"] = field
    payload["admissibility"][index]["op"] = op
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "не применяется" in caught.value.message


def test_rights_status_value_must_be_string(tmp_path, payload):
    payload["admissibility"][0]["value"] = True
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "непустая строка" in caught.value.message


@pytest.mark.parametrize("section", ["sources", "admissibility", "hold_rules"])
def test_non_mapping_entry_is_rejected(tmp_path, payload, section):
    """Строка вместо объекта не должна тихо выпадать из проверки."""
    payload[section].append("garbage-entry")
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "каждая запись" in caught.value.message


def test_admissibility_min_chars_is_positive(tmp_path, payload):
    payload["admissibility"][3]["value"] = 0
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "вне диапазона" in caught.value.message


def test_admissibility_unknown_source(tmp_path, payload):
    payload["admissibility"][0]["source"] = "S-UNKNOWN"
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "источник" in caught.value.message


# --- схема: владельцы и полномочия ---------------------------------------


def test_ownership_covers_taxonomy(tmp_path, payload):
    payload["ownership"].pop("billing")
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "все услуги" in caught.value.message


def test_ownership_sla_is_bounded(tmp_path, payload):
    payload["ownership"]["billing"]["sla_minutes"] = 0
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "sla_minutes" in caught.value.message


def test_ownership_role_must_be_declared(tmp_path, payload):
    payload["ownership"]["billing"]["escalation_role"] = "cto"
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "не объявлена" in caught.value.message


def test_authority_needs_all_labels(tmp_path, payload):
    payload["authority"].pop("service")
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "severity, service, root_cause" in caught.value.message


def test_root_cause_must_stay_advisory(tmp_path, payload):
    payload["authority"]["root_cause"]["authority"] = "vote_top3"
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "advisory" in caught.value.message


def test_authority_measured_must_be_numeric(tmp_path, payload):
    payload["authority"]["service"]["measured"]["f1_macro"] = "высокое"
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "нужно число" in caught.value.message


def test_authority_source_must_be_declared(tmp_path, payload):
    payload["authority"]["severity"]["source"] = "S-UNKNOWN"
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "источник" in caught.value.message


# --- схема: удержание и рассмотрение -------------------------------------


def test_hold_rule_prefix(tmp_path, payload):
    payload["hold_rules"][0]["rule_id"] = "HOLD-1"
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "K-HOLD-" in caught.value.message


def test_hold_rule_condition_shape(tmp_path, payload):
    payload["hold_rules"][0]["when"] = "no_matches"
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "status:" in caught.value.message


def test_hold_rule_role_must_be_approver(tmp_path, payload):
    payload["hold_rules"][0]["role"] = "on_call_engineer"
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "не утверждающая" in caught.value.message


def test_measured_reasons_are_covered_by_holds(tmp_path, payload):
    payload["hold_rules"] = [rule for rule in payload["hold_rules"] if rule["when"] != "reason:service_split_vote"]
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "не покрыты" in caught.value.message


def test_review_roles_cannot_overlap(tmp_path, payload):
    payload["review"]["submitters"] = ["on_call_engineer", "incident_manager"]
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "одновременно" in caught.value.message


def test_review_default_submitter_must_be_allowed(tmp_path, payload):
    payload["review"]["default_submitter"] = "incident_manager"
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "default_submitter" in caught.value.message


def test_review_statuses_follow_actions(tmp_path, payload):
    payload["review"]["statuses"]["override"] = "recorded"
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "pending_review" in caught.value.message


def test_review_reason_bounds(tmp_path, payload):
    payload["review"]["reason_min_chars"] = 600
    payload["review"]["max_reason_chars"] = 500
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "reason_min_chars" in caught.value.message


# --- применение: допуск ---------------------------------------------------


def card(**overrides) -> dict:
    base = {
        "incident_id": "I000001",
        "service": "billing",
        "root_cause": "change",
        "severity": "P2",
        "description": "После релиза правил тарификации пошли двойные списания у части абонентов.",
        "rights_status": "demo_allowed",
        "synthetic": True,
    }
    base.update(overrides)
    return base


def test_admissible_card_passes_all_rules():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    verdict = layer.admissible(card())
    assert verdict["admitted"] is True
    assert verdict["failed"] == []
    assert set(verdict["passed"]) == {"K-ADM-1", "K-ADM-2", "K-ADM-3", "K-ADM-4"}


@pytest.mark.parametrize(
    ("overrides", "rule"),
    [
        ({"rights_status": "restricted"}, "K-ADM-1"),
        ({"synthetic": False}, "K-ADM-2"),
        ({"service": "unknown"}, "K-ADM-3"),
        ({"description": "коротко"}, "K-ADM-4"),
    ],
)
def test_each_rule_can_reject_card(overrides, rule):
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    verdict = layer.admissible(card(**overrides))
    assert verdict["admitted"] is False
    assert rule in verdict["failed"]


def test_card_without_provenance_is_rejected():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    legacy = card()
    legacy.pop("rights_status")
    legacy.pop("synthetic")
    verdict = layer.admissible(legacy)
    assert verdict["admitted"] is False
    assert set(verdict["failed"]) == {"K-ADM-1", "K-ADM-2"}
    assert verdict["passed"] == ["K-ADM-3", "K-ADM-4"]


def test_synthetic_true_as_string_is_not_accepted_after_normalisation():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    verdict = layer.admissible(card(synthetic="true"))
    assert verdict["admitted"] is False
    assert "K-ADM-2" in verdict["failed"]


# --- применение: маршрут и полномочия ------------------------------------


def test_ownership_for_known_service():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    route = layer.ownership_for("billing")
    assert route["group"] == "Биллинг"
    assert route["sla_minutes"] == 20
    assert route["assignee_role"] == "on_call_engineer"
    assert route["basis"] == "ownership_map"


@pytest.mark.parametrize("service", [None, "unknown"])
def test_ownership_without_service_goes_to_manager(service):
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    route = layer.ownership_for(service)
    assert route["group"] is None
    assert route["assignee_role"] == "incident_manager"
    assert route["sla_minutes"] is None
    assert route["basis"] == "no_service_label"


def test_authority_blocks_are_compact_and_explicit():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    cause = layer.authority_for("root_cause")
    assert cause["authority"] == "advisory"
    assert cause["measured"]["f1_macro"] == pytest.approx(0.266042)
    assert "routing" in cause["not_used_for"]
    severity = layer.authority_for("severity")
    assert severity["authority"] == "rule_confirm"


def test_hold_reasons_for_status_and_reason():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    assert [rule["rule_id"] for rule in layer.hold_reasons("no_matches", [])] == ["K-HOLD-1"]
    split = layer.hold_reasons("ok", ["service_split_vote"])
    assert [rule["rule_id"] for rule in split] == ["K-HOLD-4"]
    assert split[0]["role"] == "incident_manager"
    assert layer.hold_reasons("ok", ["root_cause_advisory"]) == []


def test_status_for_action_and_unknown_action():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    assert layer.status_for_action("accept") == "recorded"
    assert layer.status_for_action("override") == "pending_review"
    assert layer.status_for_action("escalate") == "pending_review"
    with pytest.raises(KnowledgeError) as caught:
        layer.status_for_action("approve")
    assert caught.value.code == "invalid_action"


def test_digest_block_names_sources_without_values():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    block = layer.digest_block()
    assert block["version"] == "1.0"
    assert "S-METRICS" in block["sources"]
    assert "0.266042" not in json.dumps(block)


def test_describe_carries_reasons_and_sources():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    described = layer.describe()
    assert described["admissibility"][0]["reason"]
    assert described["sources"]
    assert described["hold_rules"]
    json.dumps(described, ensure_ascii=False, allow_nan=False)


def test_layer_does_not_expose_mutable_state():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    described = layer.describe()
    described["admissibility"][0]["reason"] = "изменено"
    assert layer.describe()["admissibility"][0]["reason"] != "изменено"


def test_payload_is_copied_on_load(tmp_path, payload):
    layer = load_from(tmp_path, payload)
    payload["version"] = "9.9"
    assert layer.version == "1.0"


def test_deep_copy_is_used_for_summary():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    first = layer.summary()
    first["counts"]["services"] = 0
    assert layer.summary()["counts"]["services"] == 7


def test_review_policy_is_a_copy():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    policy = layer.review_policy()
    policy["approvers"] = []
    assert layer.approvers == ["incident_manager"]


def test_copy_of_payload_is_not_shared():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    assert copy.deepcopy(layer.payload) == layer.payload


# --- схема: типы разделов и оставшиеся границы ----------------------------


@pytest.mark.parametrize(
    ("section", "value"),
    [("sources", None), ("admissibility", None), ("hold_rules", 5)],
)
def test_non_list_section_is_declared_as_knowledge_error(tmp_path, payload, section, value):
    payload[section] = value
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert caught.value.code == "knowledge_corrupt"


def test_bool_equals_rule_rejects_non_bool_value(tmp_path, payload):
    payload["admissibility"][1]["value"] = "true"
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert caught.value.code == "knowledge_corrupt"
    assert "synthetic" in caught.value.message


def test_hold_rule_status_must_be_a_held_target(tmp_path, payload):
    payload["hold_rules"][0]["when"] = "status:degraded"
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "не удерживается" in caught.value.message


def test_hold_rule_condition_needs_a_value(tmp_path, payload):
    payload["hold_rules"][0]["when"] = "status:"
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "нет значения" in caught.value.message


def test_in_taxonomy_rule_takes_no_value(tmp_path, payload):
    payload["admissibility"][2]["value"] = "platform"
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "in_taxonomy" in caught.value.message


def test_authority_measured_must_not_be_empty(tmp_path, payload):
    payload["authority"]["service"]["measured"] = {}
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "нужны числа" in caught.value.message


def test_authority_measured_ref_must_be_declared(tmp_path, payload):
    payload["authority"]["service"]["measured"]["ref"] = "S-UNKNOWN"
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "вне источников" in caught.value.message


def test_source_ids_are_unique(tmp_path, payload):
    payload["sources"][1]["id"] = payload["sources"][0]["id"]
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "повторяются" in caught.value.message


def test_review_statuses_must_cover_every_action(tmp_path, payload):
    payload["review"]["statuses"].pop("escalate")
    with pytest.raises(KnowledgeError) as caught:
        load_from(tmp_path, payload)
    assert "нужны действия" in caught.value.message
    assert "escalate" in caught.value.message


# --- применение: допуск на неполных карточках -----------------------------


@pytest.mark.parametrize("description", [None, 123, ["текст"], {}])
def test_admissibility_length_rule_rejects_non_string_description(description):
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    verdict = layer.admissible(card(description=description))
    assert verdict["admitted"] is False
    assert "K-ADM-4" in verdict["failed"]


def test_admissibility_missing_description_key_is_rejected():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    without = card()
    without.pop("description")
    verdict = layer.admissible(without)
    assert verdict["admitted"] is False
    assert verdict["failed"] == ["K-ADM-4"]


@pytest.mark.parametrize("label", ["unknown", "", None])
def test_admissibility_taxonomy_rule_rejects_unknown_labels(label):
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    verdict = layer.admissible(card(service=label))
    assert verdict["admitted"] is False
    assert "K-ADM-3" in verdict["failed"]


def test_admissibility_card_without_provenance_fails_rights_rules():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    legacy = card(service="unknown")
    legacy.pop("rights_status")
    legacy.pop("synthetic")
    verdict = layer.admissible(legacy)
    assert verdict["admitted"] is False
    assert verdict["failed"] == ["K-ADM-1", "K-ADM-2", "K-ADM-3"]
    assert verdict["passed"] == ["K-ADM-4"]


def test_admissibility_empty_card_is_rejected_by_all_rules():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    verdict = layer.admissible({})
    assert verdict["admitted"] is False
    assert verdict["failed"] == ["K-ADM-1", "K-ADM-2", "K-ADM-3", "K-ADM-4"]
    assert verdict["passed"] == []


def test_admissibility_does_not_mutate_card():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    original = card()
    snapshot = copy.deepcopy(original)
    layer.admissible(original)
    assert original == snapshot


def test_admissibility_checks_are_complete_for_card_with_extra_fields():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    verdict = layer.admissible(card(extra="поле не из схемы"))
    assert verdict["admitted"] is True
    assert len(verdict["passed"]) == 4


# --- применение: правила удержания ---------------------------------------


def test_hold_reasons_return_every_matching_rule_in_file_order():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    rules = layer.hold_reasons("no_matches", ["service_split_vote", "catalogue_filtered"])
    assert [rule["rule_id"] for rule in rules] == ["K-HOLD-1", "K-HOLD-4", "K-HOLD-5"]
    assert all(rule["role"] == "incident_manager" for rule in rules)
    assert all(rule["sla_minutes"] > 0 for rule in rules)


def test_hold_reasons_ignore_unknown_reason():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    assert layer.hold_reasons("ok", ["no_such_reason"]) == []
    assert layer.hold_reasons("degraded", []) == []


def test_hold_reasons_do_not_duplicate_rule_for_repeated_reason():
    layer = KnowledgeLayer.load(KNOWLEDGE_PATH)
    rules = layer.hold_reasons("ok", ["service_split_vote", "service_split_vote"])
    assert [rule["rule_id"] for rule in rules] == ["K-HOLD-4"]
