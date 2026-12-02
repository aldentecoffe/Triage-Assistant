"""Тесты ядра alpha: конфигурация, артефакт, прогноз и журнал.

Проверяется контракт, а не качество меток: качество alpha измерено в ЛР 10
на validation, и повторять его здесь нечем — test не читается.
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
from pathlib import Path

import joblib
import numpy as np
import pytest

from alpha_core import (
    ALPHA_VERSION,
    AlphaError,
    AlphaService,
    DATASET_VERSION,
    FeedbackLog,
    build_artefacts,
    find_secret_like,
    impact_table,
    load_config,
    match_impact,
    read_examples,
    select_catalogue,
    top_matches,
    vote_service,
)

from incident_taxonomy import ROOT_CAUSES, SERVICES, SEVERITIES

NORMAL_TEXT = (
    "После обновления интеграции BSS с CRM карточка клиента не открывается, "
    "операторы не могут оформить заказ на подключение тарифа, API заказов "
    "отвечает ошибкой."
)
RULE_MISS_TEXT = (
    "После вечернего релиза часть запросов к API заказов завершается ошибкой 504, "
    "задержка выросла до 30 секунд, дежурная смена подтвердила проблему."
)
EN_TEXT = (
    "In BSS operators cannot place orders for a new tariff; the client card does not "
    "open and part of the requests are processed manually."
)
OOV_TEXT = (
    "Şebeke düğümü arıza veriyor, hizmetler kullanılamıyor, ekip bilgilendirildi "
    "ve yedek hat devreye alınıyor."
)
# Запрос validation, где top-3 собраны из трёх разных услуг: на нём флаг
# «соседи разошлись» проверяется на реальном расхождении, а не на пустом месте.
MIXED_TEXT = (
    "После ротации сертификат на шлюзе просрочен; tls_handshake_errors 264 шт/мин. "
    "Интеграция с внешней системой недоступна. CI-443164, узел host-kzn116."
)


def predict(service: AlphaService, text: str, **extra):
    payload = {"description": text}
    payload.update(extra)
    return service.predict(payload)


# --- конфигурация ---------------------------------------------------------


def test_default_config_is_valid():
    config = load_config(Path(__file__).resolve().parents[1] / "config/alpha.json")
    assert config["alpha_version"] == ALPHA_VERSION
    assert config["dataset_version"] == DATASET_VERSION
    assert config["config_version"] == "1.0"
    assert len(config["config_sha256"]) == 64
    assert config["limits"]["top_k"] == 3
    assert config["secrets"]["note"]
    assert config["model"]["prompt_template"] is None


def _write_config(tmp_path: Path, raw: dict) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "alpha.json"
    path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    return path


def test_config_rejects_unknown_section(alpha_setup, tmp_path):
    raw = copy.deepcopy(alpha_setup["raw"])
    raw["unknown"] = {}
    path = _write_config(tmp_path, raw)
    with pytest.raises(AlphaError) as caught:
        load_config(path)
    assert caught.value.code == "config_invalid"


def test_config_rejects_missing_section(alpha_setup, tmp_path):
    raw = copy.deepcopy(alpha_setup["raw"])
    del raw["limits"]
    path = _write_config(tmp_path, raw)
    with pytest.raises(AlphaError) as caught:
        load_config(path)
    assert "limits" in caught.value.message


def test_config_rejects_zero_top_k(alpha_setup, tmp_path):
    raw = copy.deepcopy(alpha_setup["raw"])
    raw["limits"]["top_k"] = 0
    path = _write_config(tmp_path, raw)
    with pytest.raises(AlphaError) as caught:
        load_config(path)
    assert caught.value.code == "config_invalid"


def test_config_rejects_secret_value(alpha_setup, tmp_path):
    raw = copy.deepcopy(alpha_setup["raw"])
    raw["secrets"]["api_key"] = "12345"
    path = _write_config(tmp_path, raw)
    with pytest.raises(AlphaError) as caught:
        load_config(path)
    assert caught.value.code == "config_invalid"


def test_config_rejects_version_mismatch(alpha_setup, tmp_path):
    raw = copy.deepcopy(alpha_setup["raw"])
    raw["alpha_version"] = "9.9"
    path = _write_config(tmp_path, raw)
    with pytest.raises(AlphaError) as caught:
        load_config(path)
    assert "alpha_version" in caught.value.message


def test_config_hash_depends_on_content(alpha_setup, tmp_path):
    first = copy.deepcopy(alpha_setup["raw"])
    second = copy.deepcopy(alpha_setup["raw"])
    second["limits"]["top_k"] = 5
    hash_one = load_config(_write_config(tmp_path / "one", first))["config_sha256"]
    hash_two = load_config(_write_config(tmp_path / "two", second))["config_sha256"]
    assert hash_one != hash_two


def test_find_secret_like_catches_pair():
    assert find_secret_like('{"api_key": "abc"}')
    assert find_secret_like("token = abc")
    assert not find_secret_like('{"secrets": {"note": "секретов нет"}}')


# --- правило критичности --------------------------------------------------


def test_impact_table_matches_lab10():
    from arch_check import rule_severity, severity_table

    table = impact_table()
    assert table == severity_table()
    for phrase, severity in table:
        assert match_impact(phrase, table) == severity
    assert match_impact("текст без последствий", table) is None


def test_match_impact_takes_longest_phrase():
    table = [("заказ не оформляется", "P3"), ("операторы не могут оформить заказ", "P2")]
    assert match_impact("операторы не могут оформить заказ на тариф", table) == "P2"


def test_match_impact_ignores_case_and_spaces():
    table = [("оформление заказов остановлено", "P1")]
    assert match_impact("  ОФОРМЛЕНИЕ   заказов остановлено ", table) == "P1"


# --- каталог --------------------------------------------------------------


def test_select_catalogue_filters_rights_and_synthetic(default_splits):
    frame = default_splits["train"].copy()
    frame.loc[0, "rights_status"] = "external"
    frame.loc[1, "synthetic"] = "false"
    catalogue = select_catalogue(frame)
    assert len(catalogue) == len(frame) - 2
    ids = set(catalogue["incident_id"])
    assert frame.loc[0, "incident_id"] not in ids
    assert frame.loc[1, "incident_id"] not in ids
    assert list(catalogue["incident_id"]) == sorted(catalogue["incident_id"])


def test_select_catalogue_rejects_unknown_label(default_splits):
    frame = default_splits["train"].copy()
    frame.loc[2, "service"] = "unknown"
    with pytest.raises(AlphaError) as caught:
        select_catalogue(frame)
    assert caught.value.code == "dataset_invalid"


def test_select_catalogue_applies_knowledge_rules(default_splits, knowledge_layer):
    """Сборка и запрос пользуются одним набором правил, а не двумя похожими."""
    frame = default_splits["train"].copy()
    frame.loc[0, "description"] = "коротко"
    without = select_catalogue(frame)
    with_knowledge = select_catalogue(frame, knowledge_layer)
    assert len(without) == len(frame)
    assert len(with_knowledge) == len(frame) - 1
    assert frame.loc[0, "incident_id"] not in set(with_knowledge["incident_id"])


def test_select_catalogue_rejects_empty(default_splits):
    frame = default_splits["train"].copy()
    frame["rights_status"] = "external"
    with pytest.raises(AlphaError) as caught:
        select_catalogue(frame)
    assert caught.value.code == "catalogue_empty"


def test_select_catalogue_rejects_duplicate_ids(default_splits):
    frame = default_splits["train"].copy()
    frame.loc[1, "incident_id"] = frame.loc[0, "incident_id"]
    with pytest.raises(AlphaError) as caught:
        select_catalogue(frame)
    assert "incident_id" in caught.value.message


# --- сборка и загрузка ----------------------------------------------------


def test_build_report_matches_files(alpha_setup):
    report = alpha_setup["report"]
    assert report["catalogue_rows"] == 3600
    assert report["manifest"]["match"] is True
    assert report["vocabulary_size"] > 1000
    for name in ("index", "labels"):
        artefact = report["artefacts"][name]
        path = Path(artefact["path"])
        assert path.exists()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == artefact["sha256"]
        assert artefact["bytes"] == path.stat().st_size


def test_build_rejects_manifest_mismatch(alpha_setup, tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"vocabulary_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(AlphaError) as caught:
        build_artefacts(alpha_setup["train"], alpha_setup["config"], manifest_path=manifest)
    assert caught.value.code == "vocabulary_mismatch"


def test_build_rejects_missing_manifest(alpha_setup, tmp_path):
    with pytest.raises(AlphaError) as caught:
        build_artefacts(
            alpha_setup["train"], alpha_setup["config"], manifest_path=tmp_path / "nope.json"
        )
    assert caught.value.code == "manifest_missing"


def test_build_without_manifest_skips_check(alpha_setup, tmp_path):
    config = copy.deepcopy(alpha_setup["config"])
    config["paths"]["index_artefact"] = str(tmp_path / "index.joblib")
    config["paths"]["labels_artefact"] = str(tmp_path / "labels.joblib")
    config["paths"]["build_report"] = str(tmp_path / "build_report.json")
    report = build_artefacts(alpha_setup["train"], config, manifest_path=None)
    assert report["manifest"]["checked"] is False
    assert Path(config["paths"]["index_artefact"]).exists()


def test_load_missing_index(alpha_config, tmp_path):
    config = copy.deepcopy(alpha_config)
    config["paths"]["index_artefact"] = str(tmp_path / "missing.joblib")
    with pytest.raises(AlphaError) as caught:
        AlphaService.from_files(config)
    assert caught.value.code == "artefact_unavailable"
    assert caught.value.http_status == 503


def test_load_corrupt_index(alpha_config, tmp_path):
    config = copy.deepcopy(alpha_config)
    path = tmp_path / "index.joblib"
    path.write_bytes(b"not a joblib file")
    config["paths"]["index_artefact"] = str(path)
    with pytest.raises(AlphaError) as caught:
        AlphaService.from_files(config)
    assert caught.value.code == "artefact_unavailable"


def test_load_detects_tampered_index(alpha_config, tmp_path):
    config = copy.deepcopy(alpha_config)
    original = joblib.load(config["paths"]["index_artefact"])
    original["vocabulary_sha256"] = "0" * 64
    path = tmp_path / "index.joblib"
    joblib.dump(original, path)
    config["paths"]["index_artefact"] = str(path)
    with pytest.raises(AlphaError) as caught:
        AlphaService.from_files(config)
    assert caught.value.code == "artefact_corrupt"


def test_load_detects_labels_from_other_config(alpha_config, tmp_path):
    config = copy.deepcopy(alpha_config)
    original = joblib.load(config["paths"]["labels_artefact"])
    original["config_sha256"] = "0" * 64
    path = tmp_path / "labels.joblib"
    joblib.dump(original, path)
    config["paths"]["labels_artefact"] = str(path)
    with pytest.raises(AlphaError) as caught:
        AlphaService.from_files(config)
    assert caught.value.code == "artefact_corrupt"


def test_load_detects_manifest_mismatch(alpha_config, tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"vocabulary_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(AlphaError) as caught:
        AlphaService.from_files(alpha_config, manifest_path=manifest)
    assert caught.value.code == "vocabulary_mismatch"


def test_health_reports_labels(alpha_service):
    health = alpha_service.health()
    assert health["status"] == "ok"
    assert health["labels"]["available"] is True
    assert health["index"]["cards"] == 3600
    assert health["manifest"]["match"] is True
    assert health["config_matches_build"] is True
    assert health["build_config_sha256"] == health["config_sha256"]


def test_health_detects_config_from_other_build(alpha_config):
    config = copy.deepcopy(alpha_config)
    config["config_sha256"] = "0" * 64
    service = AlphaService.from_files(config)
    health = service.health()
    assert health["config_matches_build"] is False
    assert health["build_config_sha256"] != health["config_sha256"]


def test_health_reports_degraded_without_labels(alpha_config):
    service = AlphaService.from_files(alpha_config, ignore_labels=True)
    health = service.health()
    assert health["status"] == "degraded"
    assert health["labels"]["available"] is False


# --- прогноз --------------------------------------------------------------


def test_predict_ok_structure(alpha_service):
    status, body = predict(
        alpha_service, NORMAL_TEXT, title="Не открывается карточка в BSS", region="Краснодар"
    )
    assert status == 200
    assert body["status"] == "ok"
    assert body["request_id"] and len(body["request_id"]) == 32
    assert body["severity"]["label"] in SEVERITIES
    assert body["severity"]["basis"] == "impact_phrase"
    assert body["service"]["label"] in SERVICES
    assert 0.0 <= body["service"]["support"] <= 1.0
    assert body["root_cause"]["label"] in ROOT_CAUSES
    assert body["root_cause"]["requires_review"] is True
    assert body["root_cause"]["authority"] == "advisory"
    assert "root_cause_advisory" in body["review_reasons"]
    assert body["contract_version"] == "1.1"
    assert body["knowledge"]["version"]
    assert body["knowledge"]["admissibility"]["policy"] == "demo_allowed_only"
    assert body["routing"]["released"] is True
    assert body["routing"]["assignee_role"] == "on_call_engineer"
    assert body["review"]["priority"] == "normal"
    assert body["similar_incidents"][0]["source"]["dataset"] == "catalogue:train"
    assert body["service"]["votes"][0]["service"] == body["service"]["label"]
    assert body["human_decision_required"] is True
    assert body["catalogue_policy"] == "demo_allowed_only"
    assert body["model_versions"]["dataset"] == DATASET_VERSION
    assert body["model_versions"]["prompt_template"] is None
    assert "косинусное сходство" in body["disclaimer"]
    assert body["input"]["region"] == "Краснодар"
    assert body["input"]["title_used"] is True
    assert body["latency_ms"] >= 0.0
    assert body["degraded"] == []


def test_predict_similar_incidents_sorted(alpha_service):
    _, body = predict(alpha_service, NORMAL_TEXT)
    similar = body["similar_incidents"]
    assert 1 <= len(similar) <= 3
    scores = [card["score"] for card in similar]
    assert scores == sorted(scores, reverse=True)
    assert all(score > 0 for score in scores)
    assert len({card["incident_id"] for card in similar}) == len(similar)
    assert all(len(card["excerpt"]) <= 140 for card in similar)
    assert all(card["service"] in SERVICES for card in similar)


def test_predict_severity_from_classifier_when_phrase_missing(alpha_service):
    _, body = predict(alpha_service, RULE_MISS_TEXT)
    assert body["severity"]["basis"] == "classifier"
    assert body["severity"]["requires_review"] is True
    assert "severity_from_classifier" in body["review_reasons"]
    assert 0.0 <= body["severity"]["confidence"] <= 1.0


def test_predict_english_phrase_matches_table(alpha_service):
    _, body = predict(alpha_service, EN_TEXT)
    assert body["severity"]["label"] == "P2"
    assert body["severity"]["basis"] == "impact_phrase"


def test_predict_no_matches(alpha_service):
    status, body = predict(alpha_service, OOV_TEXT)
    assert status == 200
    assert body["status"] == "no_matches"
    assert body["severity"] is None
    assert body["service"] is None
    assert body["root_cause"] is None
    assert body["similar_incidents"] == []
    assert body["review_reasons"] == ["no_matches"]


def test_predict_fallback_without_labels(alpha_config):
    service = AlphaService.from_files(alpha_config, ignore_labels=True)
    status, body = predict(service, NORMAL_TEXT)
    assert status == 200
    assert body["status"] == "fallback"
    assert body["severity"] is None
    assert body["service"] is None
    assert body["root_cause"] is None
    assert body["similar_incidents"]
    assert body["degraded"] == ["labels_unavailable"]


def test_predict_uses_top_k_from_config(alpha_config):
    config = copy.deepcopy(alpha_config)
    config["limits"]["top_k"] = 1
    service = AlphaService.from_files(config)
    _, body = predict(service, NORMAL_TEXT)
    assert len(body["similar_incidents"]) == 1


def test_predict_review_flag_follows_threshold(alpha_config):
    # Карточка validation, где top-3 собраны из трёх разных услуг: на ней
    # флаг «соседи разошлись» срабатывает, а не проверяется на пустом месте.
    mixed = (
        "После ротации сертификат на шлюзе просрочен; tls_handshake_errors 264 шт/мин. "
        "Интеграция с внешней системой недоступна. CI-443164, узел host-kzn116."
    )
    config = copy.deepcopy(alpha_config)
    config["review"]["service_support_threshold"] = 1.0
    service = AlphaService.from_files(config)
    _, body = predict(service, mixed)
    assert body["service"]["support"] < 1.0
    assert body["service"]["requires_review"] is True
    assert "service_split_vote" in body["review_reasons"]


def test_predict_is_deterministic(alpha_service):
    _, first = predict(alpha_service, NORMAL_TEXT)
    _, second = predict(alpha_service, NORMAL_TEXT)
    assert first["request_id"] != second["request_id"]
    assert first["severity"] == second["severity"]
    assert first["service"] == second["service"]
    assert first["root_cause"] == second["root_cause"]
    assert first["similar_incidents"] == second["similar_incidents"]


def test_predict_response_is_json_serialisable(alpha_service):
    _, body = predict(alpha_service, NORMAL_TEXT)
    text = json.dumps(body, ensure_ascii=False, allow_nan=False)
    assert "NaN" not in text and "Infinity" not in text


def test_predict_empty_description(alpha_service):
    with pytest.raises(AlphaError) as caught:
        alpha_service.predict({"description": "   "})
    assert caught.value.code == "description_required"
    assert caught.value.http_status == 422


def test_predict_missing_description(alpha_service):
    with pytest.raises(AlphaError) as caught:
        alpha_service.predict({})
    assert caught.value.code == "description_required"


def test_predict_bad_type(alpha_service):
    with pytest.raises(AlphaError) as caught:
        alpha_service.predict({"description": 42})
    assert caught.value.code == "field_must_be_string"


def test_predict_bad_title_type(alpha_service):
    with pytest.raises(AlphaError) as caught:
        alpha_service.predict({"description": NORMAL_TEXT, "title": 42})
    assert caught.value.code == "field_must_be_string"


def test_predict_bad_passthrough_type(alpha_service):
    with pytest.raises(AlphaError) as caught:
        alpha_service.predict({"description": NORMAL_TEXT, "region": 42})
    assert caught.value.code == "field_must_be_string"


def test_predict_too_short(alpha_service):
    with pytest.raises(AlphaError) as caught:
        alpha_service.predict({"description": "сеть упала"})
    assert caught.value.code == "too_short"
    assert caught.value.http_status == 422


def test_predict_too_long(alpha_service):
    with pytest.raises(AlphaError) as caught:
        alpha_service.predict({"description": "сбой " * 900})
    assert caught.value.code == "too_long"
    assert caught.value.http_status == 413


def test_predict_title_too_long(alpha_service):
    with pytest.raises(AlphaError) as caught:
        alpha_service.predict({"description": NORMAL_TEXT, "title": "я" * 301})
    assert caught.value.code == "title_too_long"
    assert caught.value.http_status == 413


def test_predict_respects_character_limit(alpha_config):
    config = copy.deepcopy(alpha_config)
    config["limits"]["max_query_chars"] = 120
    service = AlphaService.from_files(config)
    with pytest.raises(AlphaError) as caught:
        predict(service, NORMAL_TEXT)
    assert caught.value.code == "too_long"


# --- поиск и голосование --------------------------------------------------


def test_top_matches_orders_ties_by_id():
    cards = [{"incident_id": "b"}, {"incident_id": "a"}, {"incident_id": "c"}]
    scores = np.array([0.5, 0.5, 0.0])
    assert top_matches(scores, cards, 3) == [1, 0]


def test_top_matches_drops_zero_scores():
    cards = [{"incident_id": "a"}, {"incident_id": "b"}]
    scores = np.array([0.0, 0.2])
    assert top_matches(scores, cards, 5) == [1]


def test_top_matches_empty_and_zero_k():
    assert top_matches(np.array([]), [], 3) == []
    assert top_matches(np.array([0.3]), [{"incident_id": "a"}], 0) == []


def test_vote_service_sums_scores():
    cards = [{"service": "bss"}, {"service": "bss"}, {"service": "ims"}]
    result = vote_service([0.4, 0.3, 0.5], cards, threshold=0.5)
    assert result["label"] == "bss"
    assert result["support"] == pytest.approx(0.7 / 1.2, rel=1e-6)
    assert result["requires_review"] is False


def test_vote_service_tie_goes_to_nearest():
    cards = [{"service": "ims"}, {"service": "bss"}]
    result = vote_service([0.2, 0.2], cards, threshold=0.5)
    assert result["label"] == "bss"


def test_vote_service_tie_goes_to_nearest_not_alphabet():
    # Суммы равны (0,25 против 0,125 + 0,125), алфавит выбрал бы bss;
    # ближайший сосед — ims с 0,25.
    cards = [{"service": "ims"}, {"service": "bss"}, {"service": "bss"}]
    result = vote_service([0.25, 0.125, 0.125], cards, threshold=0.5)
    assert result["label"] == "ims"


def test_vote_service_returns_none_without_positive_scores():
    assert vote_service([0.0, 0.0], [{"service": "bss"}, {"service": "ims"}], 0.5) is None


# --- журнал обратной связи ------------------------------------------------


def test_feedback_record_keeps_hash_not_text(alpha_service, alpha_config):
    _, body = predict(alpha_service, NORMAL_TEXT)
    record = alpha_service.feedback.record(
        {"request_id": body["request_id"], "action": "accept", "note": "ок"}
    )
    assert record["prediction"]["severity"] == body["severity"]["label"]
    assert record["action"] == "accept"
    assert record["request_hash"] == hashlib.sha256(
        " ".join(NORMAL_TEXT.lower().split()).encode("utf-8")
    ).hexdigest()
    log_text = Path(alpha_config["paths"]["feedback_log"]).read_text(encoding="utf-8")
    assert "тариф" not in log_text
    assert body["request_id"] in log_text


def test_feedback_unknown_request_id(alpha_service):
    with pytest.raises(AlphaError) as caught:
        alpha_service.feedback.record({"request_id": "0" * 32, "action": "accept"})
    assert caught.value.code == "unknown_request_id"
    assert caught.value.http_status == 404


def test_feedback_invalid_action(alpha_service):
    _, body = predict(alpha_service, NORMAL_TEXT)
    with pytest.raises(AlphaError) as caught:
        alpha_service.feedback.record({"request_id": body["request_id"], "action": "approve"})
    assert caught.value.code == "invalid_action"


def test_feedback_invalid_proposed_label(alpha_service):
    _, body = predict(alpha_service, NORMAL_TEXT)
    with pytest.raises(AlphaError) as caught:
        alpha_service.feedback.record(
            {
                "request_id": body["request_id"],
                "action": "override",
                "proposed": {"service": "unknown"},
            }
        )
    assert caught.value.code == "invalid_proposed"


def test_feedback_rejects_unknown_proposed_key(alpha_service):
    _, body = predict(alpha_service, NORMAL_TEXT)
    with pytest.raises(AlphaError) as caught:
        alpha_service.feedback.record(
            {"request_id": body["request_id"], "action": "override", "proposed": {"priority": "P1"}}
        )
    assert caught.value.code == "invalid_proposed"


def test_feedback_note_too_long(alpha_service):
    _, body = predict(alpha_service, NORMAL_TEXT)
    with pytest.raises(AlphaError) as caught:
        alpha_service.feedback.record(
            {"request_id": body["request_id"], "action": "reject", "note": "я" * 501}
        )
    assert caught.value.code == "note_too_long"


def test_feedback_memo_drops_old_requests(tmp_path, knowledge_layer):
    log = FeedbackLog(tmp_path / "feedback.jsonl", memo_size=2, knowledge=knowledge_layer)
    for index in range(3):
        log.remember({"request_id": f"id{index}", "latency_ms": 1.0}, "hash")
    with pytest.raises(AlphaError) as caught:
        log.record({"request_id": "id0", "action": "accept"})
    assert caught.value.code == "unknown_request_id"
    log.record({"request_id": "id2", "action": "accept"})


def test_feedback_requires_request_id(alpha_service):
    with pytest.raises(AlphaError) as caught:
        alpha_service.feedback.record({"action": "accept"})
    assert caught.value.code == "request_id_required"


# --- конфигурация: типы, границы, форма файла -----------------------------
#
# Первый набор тестов проверял отсутствие разделов и одно значение `top_k`.
# Здесь — неверные типы во всех числовых полях и форма самого файла: клиент
# получает 500-й код, поэтому конфигурация обязана падать до старта сервера.


def _config_with(alpha_setup, tmp_path: Path, mutate) -> Path:
    raw = copy.deepcopy(alpha_setup["raw"])
    mutate(raw)
    return _write_config(tmp_path, raw)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("limits", "top_k", "3"),
        ("limits", "top_k", 3.0),
        ("limits", "top_k", True),
        ("limits", "top_k", 0),
        ("limits", "max_body_bytes", 1023),
        ("limits", "min_query_words", 0),
        ("limits", "max_excerpt_chars", 19),
        ("limits", "max_title_chars", 0),
        ("feedback", "memo_size", 0),
        ("feedback", "memo_size", "1000"),
        ("server", "port", 0),
        ("server", "port", 65536),
        ("server", "port", "8000"),
    ],
)
def test_config_rejects_wrong_numeric_values(alpha_setup, tmp_path, section, key, value):
    path = _config_with(alpha_setup, tmp_path, lambda raw: raw[section].__setitem__(key, value))
    with pytest.raises(AlphaError) as caught:
        load_config(path)
    assert caught.value.code == "config_invalid"
    assert caught.value.http_status == 500


@pytest.mark.parametrize("value", [1.5, -0.1, "0.5", True, None])
def test_config_rejects_invalid_threshold(alpha_setup, tmp_path, value):
    path = _config_with(
        alpha_setup, tmp_path, lambda raw: raw["review"].__setitem__("service_support_threshold", value)
    )
    with pytest.raises(AlphaError) as caught:
        load_config(path)
    assert caught.value.code == "config_invalid"
    assert "service_support_threshold" in caught.value.message


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_config_accepts_threshold_boundaries(alpha_setup, tmp_path, value):
    path = _config_with(
        alpha_setup, tmp_path, lambda raw: raw["review"].__setitem__("service_support_threshold", value)
    )
    assert load_config(path)["review"]["service_support_threshold"] == value


@pytest.mark.parametrize("port", [1, 65535])
def test_config_accepts_port_boundaries(alpha_setup, tmp_path, port):
    path = _config_with(alpha_setup, tmp_path, lambda raw: raw["server"].__setitem__("port", port))
    assert load_config(path)["server"]["port"] == port


def test_config_rejects_missing_limit_key(alpha_setup, tmp_path):
    path = _config_with(alpha_setup, tmp_path, lambda raw: raw["limits"].pop("top_k"))
    with pytest.raises(AlphaError) as caught:
        load_config(path)
    assert caught.value.code == "config_invalid"
    assert "limits.top_k" in caught.value.message


def test_config_rejects_paths_with_missing_key(alpha_setup, tmp_path):
    path = _config_with(alpha_setup, tmp_path, lambda raw: raw["paths"].pop("manifest"))
    with pytest.raises(AlphaError) as caught:
        load_config(path)
    assert caught.value.code == "config_invalid"
    assert "paths" in caught.value.message


def test_config_rejects_paths_with_extra_key(alpha_setup, tmp_path):
    path = _config_with(alpha_setup, tmp_path, lambda raw: raw["paths"].__setitem__("extra", "x"))
    with pytest.raises(AlphaError) as caught:
        load_config(path)
    assert caught.value.code == "config_invalid"


def test_config_rejects_empty_path_value(alpha_setup, tmp_path):
    path = _config_with(alpha_setup, tmp_path, lambda raw: raw["paths"].__setitem__("train_csv", ""))
    with pytest.raises(AlphaError) as caught:
        load_config(path)
    assert caught.value.code == "config_invalid"
    assert "train_csv" in caught.value.message


def test_config_rejects_model_without_name(alpha_setup, tmp_path):
    path = _config_with(alpha_setup, tmp_path, lambda raw: raw["model"].pop("name"))
    with pytest.raises(AlphaError) as caught:
        load_config(path)
    assert caught.value.code == "config_invalid"
    assert "model" in caught.value.message


def test_config_rejects_dataset_version_mismatch(alpha_setup, tmp_path):
    path = _config_with(alpha_setup, tmp_path, lambda raw: raw.__setitem__("dataset_version", "9.9"))
    with pytest.raises(AlphaError) as caught:
        load_config(path)
    assert caught.value.code == "config_invalid"
    assert "dataset_version" in caught.value.message


def test_config_rejects_min_words_above_max_chars(alpha_setup, tmp_path):
    path = _config_with(alpha_setup, tmp_path, lambda raw: raw["limits"].__setitem__("min_query_words", 5000))
    with pytest.raises(AlphaError) as caught:
        load_config(path)
    assert caught.value.code == "config_invalid"
    assert "min_query_words" in caught.value.message


def test_config_rejects_non_object_json(tmp_path):
    path = tmp_path / "alpha.json"
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(AlphaError) as caught:
        load_config(path)
    assert caught.value.code == "config_invalid"
    assert caught.value.http_status == 500


def test_config_rejects_broken_json(tmp_path):
    path = tmp_path / "alpha.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(AlphaError) as caught:
        load_config(path)
    assert caught.value.code == "config_invalid"
    assert "JSON" in caught.value.message


def test_config_rejects_missing_file(tmp_path):
    with pytest.raises(AlphaError) as caught:
        load_config(tmp_path / "nope.json")
    assert caught.value.code == "config_invalid"
    assert caught.value.http_status == 500


# --- артефакт: повреждения и отсутствие манифеста --------------------------


@pytest.mark.parametrize(
    "field",
    ["vectorizer", "matrix", "cards", "vocabulary_sha256", "model_versions"],
)
def test_load_rejects_index_without_required_field(alpha_config, tmp_path, field):
    bundle = dict(joblib.load(alpha_config["paths"]["index_artefact"]))
    del bundle[field]
    path = tmp_path / "index.joblib"
    joblib.dump(bundle, path)
    config = copy.deepcopy(alpha_config)
    config["paths"]["index_artefact"] = str(path)
    with pytest.raises(AlphaError) as caught:
        AlphaService.from_files(config)
    assert caught.value.code == "artefact_corrupt"
    assert caught.value.http_status == 503
    assert field in caught.value.message


def test_load_rejects_unreadable_labels(alpha_config, tmp_path):
    path = tmp_path / "labels.joblib"
    path.write_bytes(b"not a joblib file")
    config = copy.deepcopy(alpha_config)
    config["paths"]["labels_artefact"] = str(path)
    with pytest.raises(AlphaError) as caught:
        AlphaService.from_files(config)
    assert caught.value.code == "artefact_unavailable"
    assert caught.value.http_status == 503


def test_load_without_labels_file_falls_back(alpha_config, tmp_path):
    config = copy.deepcopy(alpha_config)
    config["paths"]["labels_artefact"] = str(tmp_path / "nope.joblib")
    service = AlphaService.from_files(config)
    assert service.health()["status"] == "degraded"
    status, body = predict(service, NORMAL_TEXT)
    assert status == 200
    assert body["status"] == "fallback"
    assert body["degraded"] == ["labels_unavailable"]


def test_load_reports_missing_manifest_at_load(alpha_config, tmp_path):
    config = copy.deepcopy(alpha_config)
    config["paths"]["manifest"] = str(tmp_path / "nope.json")
    with pytest.raises(AlphaError) as caught:
        AlphaService.from_files(config)
    assert caught.value.code == "manifest_missing"
    assert caught.value.http_status == 503


def test_load_reports_broken_manifest_at_load(alpha_config, tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{", encoding="utf-8")
    with pytest.raises(AlphaError) as caught:
        AlphaService.from_files(alpha_config, manifest_path=manifest)
    assert caught.value.code == "manifest_missing"
    assert caught.value.http_status == 503


def test_load_rejects_index_that_is_not_a_mapping(alpha_config, tmp_path):
    path = tmp_path / "index.joblib"
    joblib.dump(42, path)
    config = copy.deepcopy(alpha_config)
    config["paths"]["index_artefact"] = str(path)
    with pytest.raises(AlphaError) as caught:
        AlphaService.from_files(config)
    assert caught.value.code == "artefact_corrupt"
    assert caught.value.http_status == 503


def test_load_rejects_labels_that_are_not_a_mapping(alpha_config, tmp_path):
    path = tmp_path / "labels.joblib"
    joblib.dump([1, 2, 3], path)
    config = copy.deepcopy(alpha_config)
    config["paths"]["labels_artefact"] = str(path)
    with pytest.raises(AlphaError) as caught:
        AlphaService.from_files(config)
    assert caught.value.code == "artefact_corrupt"


def test_load_rejects_manifest_that_is_not_an_object(alpha_config, tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(AlphaError) as caught:
        AlphaService.from_files(alpha_config, manifest_path=manifest)
    assert caught.value.code in {"manifest_missing", "vocabulary_mismatch"}


def test_load_rejects_index_with_broken_matrix(alpha_config, tmp_path):
    bundle = dict(joblib.load(alpha_config["paths"]["index_artefact"]))
    bundle["matrix"] = None
    path = tmp_path / "index.joblib"
    joblib.dump(bundle, path)
    config = copy.deepcopy(alpha_config)
    config["paths"]["index_artefact"] = str(path)
    with pytest.raises(AlphaError) as caught:
        AlphaService.from_files(config)
    assert caught.value.code == "artefact_corrupt"


# --- прогноз: предельные длины и число слов --------------------------------


def _text_of_length(length: int) -> str:
    """Текст ровно заданной длины: слова из словаря плюс хвост нужного размера.

    «сервис» занимает 6 символов и по одному пробелу между словами, поэтому
    блок из n слов весит 7n − 1; хвост добирает остаток до нужных 4 000.
    """
    base = ["сервис"] * (length // 7)
    used = 7 * len(base) - 1 if base else 0
    tail = length - used - 1
    assert tail >= 1, "для такой длины построение не работает"
    return " ".join(base + ["я" * tail])


def test_text_helper_builds_exact_lengths():
    for length in (100, 3699, 4000, 4001):
        assert len(_text_of_length(length)) == length


def test_predict_accepts_exactly_max_chars(alpha_service):
    text = _text_of_length(4000)
    status, body = predict(alpha_service, text)
    assert status == 200
    assert body["input"]["char_len"] == 4000
    assert body["input"]["token_count"] == text.count(" ") + 1


def test_predict_rejects_one_char_over_max(alpha_service):
    with pytest.raises(AlphaError) as caught:
        predict(alpha_service, _text_of_length(4001))
    assert caught.value.code == "too_long"
    assert caught.value.http_status == 413
    assert "4000" in caught.value.message


def test_predict_counts_title_and_description_together(alpha_config):
    title = "я" * 300
    service = AlphaService.from_files(alpha_config)
    status, body = predict(service, _text_of_length(3699), title=title)
    assert status == 200
    assert body["input"]["char_len"] == 4000
    with pytest.raises(AlphaError) as caught:
        predict(service, _text_of_length(3700), title=title)
    assert caught.value.code == "too_long"


def test_predict_limit_is_checked_after_normalisation(alpha_config):
    # Двойные пробелы: сырой текст длиннее лимита, нормализованный — ровно 4 000.
    raw = "  ".join(_text_of_length(4000).split(" "))
    assert len(raw) > 4000
    service = AlphaService.from_files(alpha_config)
    status, body = predict(service, raw)
    assert status == 200
    assert body["input"]["char_len"] == 4000


def test_predict_accepts_exactly_min_words(alpha_service):
    status, body = predict(alpha_service, "a b c d e")
    assert status == 200
    assert body["input"]["token_count"] == 5


def test_predict_rejects_one_word_short(alpha_service):
    with pytest.raises(AlphaError) as caught:
        predict(alpha_service, "a b c d")
    assert caught.value.code == "too_short"
    assert caught.value.http_status == 422
    assert "4" in caught.value.message


@pytest.mark.parametrize("blank", ["   ", "\t\n ", "\u00a0", "\u2003", "\n\n"])
def test_predict_blank_description_is_empty(alpha_service, blank):
    with pytest.raises(AlphaError) as caught:
        alpha_service.predict({"description": blank})
    assert caught.value.code == "description_required"


def test_predict_title_at_limit_is_accepted(alpha_service):
    status, body = predict(alpha_service, NORMAL_TEXT, title="я" * 300)
    assert status == 200
    assert body["input"]["title_used"] is True


def test_predict_title_limit_applies_after_strip(alpha_service):
    status, body = predict(alpha_service, NORMAL_TEXT, title="  " + "я" * 300 + "  ")
    assert status == 200
    assert body["input"]["title_used"] is True


def test_predict_empty_title_is_not_used(alpha_service):
    status, body = predict(alpha_service, NORMAL_TEXT, title="")
    assert status == 200
    assert body["input"]["title_used"] is False


def test_predict_null_title_is_not_used(alpha_service):
    status, body = alpha_service.predict({"description": NORMAL_TEXT, "title": None})
    assert status == 200
    assert body["input"]["title_used"] is False


def test_predict_input_has_no_extra_keys_without_passthrough(alpha_service):
    _, body = predict(alpha_service, NORMAL_TEXT)
    assert set(body["input"]) == {"char_len", "token_count", "title_used"}


def test_predict_passes_monitoring_source_and_region(alpha_service):
    _, body = predict(alpha_service, NORMAL_TEXT, monitoring_source="Prometheus", region="Краснодар")
    assert body["input"]["monitoring_source"] == "Prometheus"
    assert body["input"]["region"] == "Краснодар"
    assert "monitoring_source" not in body["model_versions"]


def test_predict_punctuation_only_is_too_short(alpha_service):
    # Слово — токен хотя бы с одной буквой или цифрой: тире не проходят порог.
    with pytest.raises(AlphaError) as caught:
        predict(alpha_service, "— — — — —")
    assert caught.value.code == "too_short"
    assert caught.value.http_status == 422


# --- k и порог услуги -----------------------------------------------------


def test_top_k_one_votes_with_full_support(alpha_config):
    config = copy.deepcopy(alpha_config)
    config["limits"]["top_k"] = 1
    service = AlphaService.from_files(config)
    _, body = predict(service, NORMAL_TEXT)
    assert len(body["similar_incidents"]) == 1
    assert body["service"]["support"] == 1.0
    assert body["service"]["requires_review"] is False
    assert "service_split_vote" not in body["review_reasons"]


def test_top_k_more_than_catalogue_returns_only_matches(alpha_config):
    config = copy.deepcopy(alpha_config)
    config["limits"]["top_k"] = 50
    service = AlphaService.from_files(config)
    _, body = predict(service, NORMAL_TEXT)
    similar = body["similar_incidents"]
    assert 1 <= len(similar) <= 50
    assert all(card["score"] > 0 for card in similar)


@pytest.mark.parametrize(
    ("scores", "threshold", "expected_support", "expected_flag"),
    [
        ([0.5, 0.5], 0.5, 0.5, False),
        ([0.5, 0.5], 0.51, 0.5, True),
        ([0.4, 0.35, 0.25], 0.5, 0.4, True),
        ([0.4, 0.35, 0.25], 0.4, 0.4, False),
        ([0.7, 0.3], 1.0, 0.7, True),
        ([0.6, 0.4], 0.0, 0.6, False),
    ],
)
def test_vote_service_threshold_boundary(scores, threshold, expected_support, expected_flag):
    cards = [{"service": ordered} for ordered in ("bss", "ims", "platform")[: len(scores)]]
    result = vote_service(scores, cards, threshold)
    assert result["support"] == pytest.approx(expected_support, rel=1e-6)
    assert result["requires_review"] is expected_flag


def test_vote_service_ignores_not_finite_scores():
    result = vote_service(
        [float("nan"), 0.4],
        [{"service": "bss"}, {"service": "ims"}],
        threshold=0.5,
    )
    assert result == {"label": "ims", "support": 1.0, "requires_review": False}


def test_service_review_flag_disabled_by_zero_threshold(alpha_config):
    config = copy.deepcopy(alpha_config)
    config["review"]["service_support_threshold"] = 0.0
    service = AlphaService.from_files(config)
    _, body = predict(service, MIXED_TEXT)
    assert body["service"]["support"] < 0.5
    assert body["service"]["requires_review"] is False
    assert "service_split_vote" not in body["review_reasons"]


def test_service_review_flag_not_set_when_support_reaches_one(alpha_config):
    config = copy.deepcopy(alpha_config)
    config["review"]["service_support_threshold"] = 1.0
    service = AlphaService.from_files(config)
    _, body = predict(service, NORMAL_TEXT)
    assert body["service"]["support"] == 1.0
    assert body["service"]["requires_review"] is False


# --- журнал обратной связи: повтор и размер памятки -----------------------


def test_feedback_repeated_record_is_appended(alpha_service, alpha_config):
    _, body = predict(alpha_service, NORMAL_TEXT)
    request_id = body["request_id"]
    first = alpha_service.feedback.record({"request_id": request_id, "action": "accept"})
    second = alpha_service.feedback.record(
        {
            "request_id": request_id,
            "action": "override",
            "proposed": {"severity": "P4"},
            "note": "вручную",
            "actor": "sre_demo",
            "actor_role": "on_call_engineer",
        }
    )
    assert first["request_hash"] == second["request_hash"]
    lines = Path(alpha_config["paths"]["feedback_log"]).read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    records = [json.loads(line) for line in lines]
    assert [record["action"] for record in records] == ["accept", "override"]
    assert records[1]["proposed"] == {"severity": "P4"}
    assert records[1]["status"] == "pending_review"
    # Памятка не забывает id после записи: третье решение по тому же ответу тоже принимается.
    third = alpha_service.feedback.record({"request_id": request_id, "action": "reject"})
    assert third["action"] == "reject"


def test_feedback_record_has_declared_fields(alpha_service):
    _, body = predict(alpha_service, NORMAL_TEXT)
    record = alpha_service.feedback.record({"request_id": body["request_id"], "action": "accept"})
    assert set(record) == {
        "kind",
        "record_version",
        "event_id",
        "item_id",
        "request_id",
        "incident_id",
        "received_at",
        "actor",
        "actor_role",
        "action",
        "status",
        "proposed",
        "note",
        "request_hash",
        "prediction",
        "model_versions",
        "knowledge",
        "latency_ms",
        "model_updated",
        "data_version_changed",
    }
    assert record["kind"] == "feedback"
    assert record["record_version"] == "2.0"
    assert record["status"] == "recorded"
    assert record["item_id"] is None
    assert record["received_at"].endswith("Z")
    assert set(record["prediction"]) == {"severity", "service", "root_cause"}
    assert record["model_updated"] is False
    assert record["data_version_changed"] is False
    json.dumps(record, ensure_ascii=False, allow_nan=False)


def test_feedback_accepts_no_matches_response(alpha_service):
    _, body = predict(alpha_service, OOV_TEXT)
    record = alpha_service.feedback.record({"request_id": body["request_id"], "action": "accept"})
    assert record["prediction"] == {"severity": None, "service": None, "root_cause": None}


def test_feedback_memo_size_one_keeps_only_last(tmp_path, knowledge_layer):
    log = FeedbackLog(tmp_path / "feedback.jsonl", memo_size=1, knowledge=knowledge_layer)
    log.remember({"request_id": "first", "latency_ms": 1.0}, "hash-one")
    log.remember({"request_id": "second", "latency_ms": 2.0}, "hash-two")
    with pytest.raises(AlphaError) as caught:
        log.record({"request_id": "first", "action": "accept"})
    assert caught.value.code == "unknown_request_id"
    assert log.record({"request_id": "second", "action": "accept"})["request_hash"] == "hash-two"


@pytest.mark.parametrize("size", [0, -3])
def test_feedback_memo_size_must_be_positive(tmp_path, size, knowledge_layer):
    with pytest.raises(AlphaError) as caught:
        FeedbackLog(tmp_path / "feedback.jsonl", memo_size=size, knowledge=knowledge_layer)
    assert caught.value.code == "config_invalid"
    assert caught.value.http_status == 500


def test_service_takes_memo_size_from_config(alpha_config):
    config = copy.deepcopy(alpha_config)
    config["feedback"]["memo_size"] = 7
    service = AlphaService.from_files(config)
    assert service.feedback.memo_size == 7


@pytest.mark.parametrize("proposed", [{}, [], "P1", ""])
def test_feedback_rejects_empty_or_non_object_proposed(alpha_service, proposed):
    _, body = predict(alpha_service, NORMAL_TEXT)
    with pytest.raises(AlphaError) as caught:
        alpha_service.feedback.record(
            {"request_id": body["request_id"], "action": "override", "proposed": proposed}
        )
    assert caught.value.code == "invalid_proposed"


def test_feedback_note_at_limit_is_accepted(alpha_service):
    _, body = predict(alpha_service, NORMAL_TEXT)
    record = alpha_service.feedback.record(
        {"request_id": body["request_id"], "action": "accept", "note": "я" * 500}
    )
    assert len(record["note"]) == 500


# --- файл примеров --------------------------------------------------------


def test_read_examples_wraps_single_object(tmp_path):
    path = tmp_path / "examples.json"
    path.write_text(json.dumps({"description": "текст"}), encoding="utf-8")
    assert read_examples(path) == [{"description": "текст"}]


def test_read_examples_reads_list(tmp_path):
    path = tmp_path / "examples.json"
    payload = [{"description": "первый"}, {"description": "второй"}]
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert read_examples(path) == payload


@pytest.mark.parametrize("body", ["5", '"text"', '[{"a": 1}, 2]', "null"])
def test_read_examples_rejects_non_objects(tmp_path, body):
    path = tmp_path / "examples.json"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(AlphaError) as caught:
        read_examples(path)
    assert caught.value.code == "examples_invalid"
    assert caught.value.http_status == 422


def test_read_examples_rejects_missing_file(tmp_path):
    with pytest.raises(AlphaError) as caught:
        read_examples(tmp_path / "nope.json")
    assert caught.value.code == "examples_invalid"


def test_feedback_latency_is_positive(alpha_service):
    _, body = predict(alpha_service, NORMAL_TEXT)
    assert body["latency_ms"] > 0.0


# --- целостность сборки ----------------------------------------------------


def test_build_id_is_shared_and_reported(alpha_setup):
    config = alpha_setup["config"]
    index = joblib.load(config["paths"]["index_artefact"])
    labels = joblib.load(config["paths"]["labels_artefact"])
    report = alpha_setup["report"]
    assert index["build_id"] == labels["build_id"] == report["build_id"]


def test_build_leaves_no_temporary_files(alpha_setup):
    root = alpha_setup["root"]
    assert not list(root.glob("*.tmp"))
    assert not list((root / "results").glob("*.tmp"))


def _rewrite_labels(alpha_config, tmp_path, mutate):
    bundle = dict(joblib.load(alpha_config["paths"]["labels_artefact"]))
    mutate(bundle)
    path = tmp_path / "labels.joblib"
    joblib.dump(bundle, path)
    config = copy.deepcopy(alpha_config)
    config["paths"]["labels_artefact"] = str(path)
    return config


def test_load_rejects_labels_without_build_id(alpha_config, tmp_path):
    config = _rewrite_labels(alpha_config, tmp_path, lambda bundle: bundle.pop("build_id"))
    with pytest.raises(AlphaError) as caught:
        AlphaService.from_files(config)
    assert caught.value.code == "artefact_corrupt"


def test_load_rejects_labels_without_config_hash(alpha_config, tmp_path):
    config = _rewrite_labels(alpha_config, tmp_path, lambda bundle: bundle.pop("config_sha256"))
    with pytest.raises(AlphaError) as caught:
        AlphaService.from_files(config)
    assert caught.value.code == "artefact_corrupt"


def test_load_rejects_labels_from_other_build(alpha_config, tmp_path):
    config = _rewrite_labels(
        alpha_config, tmp_path, lambda bundle: bundle.__setitem__("build_id", "0" * 32)
    )
    with pytest.raises(AlphaError) as caught:
        AlphaService.from_files(config)
    assert caught.value.code == "artefact_corrupt"


def test_load_rejects_matrix_with_wrong_width(alpha_config, tmp_path):
    bundle = dict(joblib.load(alpha_config["paths"]["index_artefact"]))
    bundle["matrix"] = np.zeros((len(bundle["cards"]), 5))
    path = tmp_path / "index.joblib"
    joblib.dump(bundle, path)
    config = copy.deepcopy(alpha_config)
    config["paths"]["index_artefact"] = str(path)
    with pytest.raises(AlphaError) as caught:
        AlphaService.from_files(config)
    assert caught.value.code == "artefact_corrupt"


def test_load_rejects_card_outside_taxonomy(alpha_config, tmp_path):
    bundle = dict(joblib.load(alpha_config["paths"]["index_artefact"]))
    bundle["cards"] = [dict(card) for card in bundle["cards"]]
    bundle["cards"][0]["service"] = "alien"
    path = tmp_path / "index.joblib"
    joblib.dump(bundle, path)
    config = copy.deepcopy(alpha_config)
    config["paths"]["index_artefact"] = str(path)
    with pytest.raises(AlphaError) as caught:
        AlphaService.from_files(config)
    assert caught.value.code == "artefact_corrupt"


def test_load_rejects_model_with_unknown_classes(alpha_config, tmp_path):
    def mutate(bundle):
        bundle["cause_model"] = copy.deepcopy(bundle["cause_model"])
        bundle["cause_model"].classes_ = np.array(["alien"])

    config = _rewrite_labels(alpha_config, tmp_path, mutate)
    with pytest.raises(AlphaError) as caught:
        AlphaService.from_files(config)
    assert caught.value.code == "artefact_corrupt"


def test_build_from_config_reports_empty_csv(alpha_config, tmp_path):
    from alpha_core import build_from_config

    path = tmp_path / "train.csv"
    path.write_text("", encoding="utf-8")
    config = copy.deepcopy(alpha_config)
    config["paths"]["train_csv"] = str(path)
    with pytest.raises(AlphaError) as caught:
        build_from_config(config)
    assert caught.value.code == "dataset_invalid"


def test_feedback_log_is_thread_safe(tmp_path, knowledge_layer):
    log = FeedbackLog(tmp_path / "feedback.jsonl", memo_size=50, knowledge=knowledge_layer)
    for index in range(30):
        log.remember({"request_id": f"id{index}", "latency_ms": 1.0}, "hash")

    failures: list[Exception] = []

    def worker(index: int) -> None:
        try:
            log.record({"request_id": f"id{index}", "action": "accept"})
        except Exception as error:  # noqa: BLE001 - тест должен увидеть любую ошибку
            failures.append(error)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(30)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert failures == []
    lines = (tmp_path / "feedback.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 30
