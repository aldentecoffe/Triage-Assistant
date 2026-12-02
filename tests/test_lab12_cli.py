"""Тесты замеров ЛР 12: `hitl_check` и `knowledge_probe` на малом наборе.

Полный `measure` идёт по 1 200 карточкам validation и читает артефакт из `models/`.
Здесь те же функции вызываются на артефакте, собранном в temp (фикстура
`alpha_config`), и на первых строках validation, поэтому тест не зависит от
локальных файлов и укладывается в секунды. Проверяется то, что нельзя увидеть
в юнит-тестах модулей: детерминизм JSON, счётчики и отказные пути.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import hitl_check
import knowledge_probe
from alpha_core import AlphaService
from incident_taxonomy import ROOT_CAUSES


@pytest.fixture()
def small_validation(tmp_path, default_splits) -> Path:
    """Первые шесть карточек validation в отдельном файле: замер без 1 200 строк."""
    frame = default_splits["validation"].head(6).copy()
    path = tmp_path / "validation_small.csv"
    frame.to_csv(path, index=False)
    return path


@pytest.fixture()
def measure_config(alpha_config, monkeypatch, small_validation):
    monkeypatch.setattr(hitl_check, "VALIDATION_FILE", str(small_validation))
    return alpha_config


# --- замер: детерминизм и счётчики ----------------------------------------


def test_measure_is_deterministic(measure_config):
    first = hitl_check.measure(measure_config)
    second = hitl_check.measure(measure_config)
    assert first == second
    assert hitl_check.measure_markdown(first) == hitl_check.measure_markdown(second)
    # В отчёте нет времени: JSON должен переживать строгую запись без NaN.
    json.dumps(first, ensure_ascii=False, allow_nan=False)


def test_measure_counters_add_up(measure_config):
    payload = hitl_check.measure(measure_config)
    hold = payload["hold"]
    assert payload["queries"] == 6
    assert hold["released"] + hold["held"] == payload["queries"]
    assert sum(payload["statuses"].values()) == payload["queries"]
    assert set(payload["accuracy"]) == {"severity", "service", "root_cause"}
    assert hold["rule_verdict"] in {"gate", "informational"}
    assert hold["rule_threshold"] == pytest.approx(0.10)
    assert sum(payload["routing"]["assignee"].values()) == payload["queries"]
    assert payload["validation_file"].endswith("validation_small.csv")


def test_measure_admissibility_probe_is_part_of_report(measure_config):
    payload = hitl_check.measure(measure_config)
    probe = payload["admissibility"]
    assert probe["verdict"] == "filtered"
    assert probe["visible"] is False
    assert probe["poisoned_card"] not in probe["shown"]
    assert probe["filtered"] >= 1
    assert probe["checked"] >= 1


def test_measure_without_validation_file_is_declared(alpha_config, monkeypatch, tmp_path):
    monkeypatch.setattr(hitl_check, "VALIDATION_FILE", str(tmp_path / "absent.csv"))
    with pytest.raises(SystemExit):
        hitl_check.measure(alpha_config)


def test_measure_markdown_follows_verdict(measure_config):
    payload = hitl_check.measure(measure_config)
    payload["hold"]["rule_verdict"] = "gate"
    as_gate = hitl_check.measure_markdown(payload)
    assert "работает как гейт" in as_gate
    payload["hold"]["rule_verdict"] = "informational"
    as_flag = hitl_check.measure_markdown(payload)
    assert "информационное" in as_flag
    assert "работает как гейт" not in as_flag


# --- допуск: «отравленная» карточка ---------------------------------------


def test_admissibility_probe_filters_poisoned_card(alpha_config, small_validation):
    service = AlphaService.from_files(alpha_config)
    frame = pd.read_csv(small_validation)
    first = hitl_check.admissibility_probe(service, frame)
    second = hitl_check.admissibility_probe(service, frame)
    assert first == second
    assert first["verdict"] == "filtered"
    assert first["visible"] is False
    assert "I999999" not in first["shown"]
    assert first["body_status"] in {"ok", "no_matches"}
    assert "K-ADM-1" in first["admitted_rules"]


# --- схема потока ---------------------------------------------------------


def test_flow_figure_writes_png(tmp_path):
    path = hitl_check.flow_figure(tmp_path / "figures" / "feedback_flow.png")
    assert path.exists()
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert path.stat().st_size > 10_000


# --- демонстрация двух случаев --------------------------------------------


def test_demo_keeps_artefacts_and_exports_patch(alpha_config, tmp_path):
    payload = hitl_check.demo(alpha_config, results_dir=tmp_path)
    assert payload["unchanged"]["artefacts_equal"] is True
    assert payload["unchanged"]["labels_unchanged"] is True
    correction = payload["case_correction"]
    assert correction["feedback"]["status"] == "pending_review"
    assert correction["item_id"].startswith("rv_")
    assert correction["feedback"]["body"]["item_id"] == correction["item_id"]
    assert correction["queue_before"]["body"]["count"] == 1
    assert correction["queue_after"]["body"]["count"] == 0
    assert {name: case["http_status"] for name, case in correction["refusals"].items()} == {
        "role": 403,
        "self_approval": 403,
        "short_reason": 422,
    }
    assert correction["approve"]["body"]["item"]["state"] == "approved"
    assert correction["repeat"]["body"]["idempotent"] is True
    assert correction["conflict"]["http_status"] == 409
    assert correction["conflict"]["error"] == "review_transition_forbidden"
    assert correction["unknown_item"]["http_status"] == 404
    escalation = payload["case_escalation"]
    assert escalation["feedback"]["status"] == "pending_review"
    assert escalation["approve"]["body"]["applied_to_dataset"] is False
    patch = payload["patch"]
    assert patch["applied"] is False
    assert patch["counts"] == {"approved_items": 2, "entries": 1, "disputed": 1, "skipped": 0}
    assert (tmp_path / "dataset_patch_example.json").exists()
    stored = json.loads((tmp_path / "dataset_patch_example.json").read_text(encoding="utf-8"))
    assert stored["patch_sha256"] == patch["patch_sha256"]


# --- измеренная и отклонённая альтернатива --------------------------------


def test_knowledge_signals_cover_taxonomy():
    assert set(knowledge_probe.CAUSE_SIGNALS) == set(ROOT_CAUSES)
    for cause, markers in knowledge_probe.CAUSE_SIGNALS.items():
        assert markers, cause
        assert len(set(markers)) == len(markers), cause


def test_hint_is_case_insensitive_and_uses_frozen_markers():
    label, matched = knowledge_probe.hint("ПОСЛЕ РЕЛИЗА правил тарификации пошли двойные списания")
    assert label == "change"
    assert any("релиз" in marker for marker in matched)


def test_hint_returns_nothing_without_markers():
    assert knowledge_probe.hint("всё штатно, обращений нет") == (None, [])


def test_hint_breaks_tie_alphabetically():
    label, matched = knowledge_probe.hint("диск утечк")
    assert label == "hardware"
    assert len(matched) == 1


def test_knowledge_probe_is_deterministic(alpha_config, small_validation):
    first = knowledge_probe.measure(alpha_config, validation_path=small_validation)
    second = knowledge_probe.measure(alpha_config, validation_path=small_validation)
    assert first == second
    assert knowledge_probe.markdown(first) == knowledge_probe.markdown(second)
    json.dumps(first, ensure_ascii=False, allow_nan=False)
    assert first["queries"] == 6
    assert first["verdict"] == "rejected"
    assert set(first["per_cause"]) == set(ROOT_CAUSES)
    assert set(first["signals"]) == set(ROOT_CAUSES)
    assert first["coverage"] is not None


def test_knowledge_probe_without_validation_file_is_declared(alpha_config, tmp_path):
    with pytest.raises(SystemExit):
        knowledge_probe.measure(alpha_config, validation_path=tmp_path / "absent.csv")
