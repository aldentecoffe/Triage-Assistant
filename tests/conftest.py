"""Общие фикстуры тестов лабораторных 4–6.

Набор размера по умолчанию генерируется один раз за прогон: он нужен
нескольким модулям, а генерация и очистка не бесплатны. Модули ниже
только нарезают из него нужные куски.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from generate_incidents import build_rows  # noqa: E402
from prepare_dataset import clean  # noqa: E402
from split_dataset import assign  # noqa: E402

SPLIT_ORDER = ("train", "validation", "test")


@pytest.fixture(scope="session")
def default_frame() -> pd.DataFrame:
    """Очищенный набор размера по умолчанию (6 000 записей) с назначенными split."""
    cleaned, _ = clean(pd.DataFrame(build_rows()))
    return assign(cleaned)


@pytest.fixture(scope="session")
def default_splits(default_frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Три выборки набора по умолчанию, разделённые по полю split."""
    return {
        split: default_frame[default_frame["split"] == split].reset_index(drop=True)
        for split in SPLIT_ORDER
    }


# --- ЛР 11: маленький alpha-артефакт -------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def alpha_setup(tmp_path_factory, default_splits):
    """Собирает alpha-артефакт на train один раз за прогон.

    Конфигурация копируется из `config/alpha.json`, но пути ведут в temp:
    тесты не перезаписывают рабочий артефакт и журнал. Манифест пишется
    заранее, поэтому сборка проверяет настоящий отпечаток словаря.
    """
    import copy
    import json

    from alpha_core import build_artefacts, load_config, select_catalogue
    from prepare_features import fit_vectorizer, vocabulary_hash

    root = tmp_path_factory.mktemp("alpha")
    train = default_splits["train"]
    catalogue = select_catalogue(train)
    train_path = root / "train.csv"
    train.to_csv(train_path, index=False)

    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps({"vocabulary_sha256": vocabulary_hash(fit_vectorizer(catalogue))}),
        encoding="utf-8",
    )

    raw = json.loads((PROJECT_ROOT / "config/alpha.json").read_text(encoding="utf-8"))
    raw["paths"] = {
        "train_csv": str(train_path),
        "manifest": str(manifest_path),
        "index_artefact": str(root / "alpha_index.joblib"),
        "labels_artefact": str(root / "alpha_labels.joblib"),
        "feedback_log": str(root / "feedback.jsonl"),
        "build_report": str(root / "results" / "build_report.json"),
        "report_dir": str(root / "results"),
    }
    config_path = root / "alpha.json"
    config_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    config = load_config(config_path)
    report = build_artefacts(train, config, manifest_path=manifest_path)
    return {
        "config": config,
        "raw": copy.deepcopy(raw),
        "root": root,
        "config_path": config_path,
        "manifest_path": manifest_path,
        "report": report,
        "train": train,
    }


@pytest.fixture()
def alpha_config(alpha_setup, tmp_path):
    """Копия конфигурации с отдельным журналом обратной связи на тест."""
    import copy

    config = copy.deepcopy(alpha_setup["config"])
    config["paths"]["feedback_log"] = str(tmp_path / "feedback.jsonl")
    return config


@pytest.fixture()
def alpha_service(alpha_config):
    from alpha_core import AlphaService

    return AlphaService.from_files(alpha_config)


@pytest.fixture()
def alpha_client(alpha_config, alpha_service):
    from fastapi.testclient import TestClient

    from alpha_api import create_app

    app = create_app(config=alpha_config, service=alpha_service)
    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="session")
def knowledge_layer():
    """Слой знаний ЛР 12: тот же файл, что читает сервис."""
    from knowledge_layer import KnowledgeLayer

    return KnowledgeLayer.load(
        PROJECT_ROOT / "config/knowledge.json",
        expected_alpha="1.0",
        expected_dataset="1.1",
    )

