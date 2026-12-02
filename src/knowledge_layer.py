"""Слой знаний ЛР 12: политика допуска, маршрутизация и полномочия меток.

Файл знаний (`config/knowledge.json`) — версионируемый артефакт, а не проза в
README. Он читается один раз при старте сервиса и участвует в вычислении:

* **допуск** (K-ADM) отсекает карточки, на которых нельзя строить ответ,
  поэтому каталог проверяется не только при сборке, но и на каждом запросе;
* **маршрутизация** (ownership + K-HOLD) определяет, какой группе уходит
  инцидент, с каким SLA и надо ли удержать ответ до решения человека;
* **полномочия меток** (authority) объявляют, что именно человек подтверждает:
  критичность — прочтение фразы последствия, услугу — раскладку голосов,
  причину — ничего, кроме собственного решения, потому что качество ниже
  порога плана.

У каждой записи есть `source`: ссылка на документ или измерение. Запись без
источника не проходит проверку схемы — это защита от «знания», которое живёт
только в тексте отчёта.

Модуль не импортирует `alpha_core`, чтобы не было цикла: ошибки объявлены
здесь, ядро переводит их в свои коды на границе загрузки.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from incident_taxonomy import ROOT_CAUSES, SERVICES, SEVERITIES

KNOWLEDGE_VERSION = "1.0"
CONTRACT_VERSION = "1.1"
DEFAULT_KNOWLEDGE_PATH = Path("config/knowledge.json")

ADMISSIBILITY_OPS = {"equals", "min_chars", "in_taxonomy"}
ADMISSIBILITY_FIELDS = {"rights_status", "synthetic", "labels", "description"}
AUTHORITY_LABELS = ("severity", "service", "root_cause")
AUTHORITY_KINDS = {"rule_confirm", "vote_top3", "advisory"}
HOLD_TARGETS = {"ok", "no_matches", "fallback"}
REVIEW_ACTIONS = ("accept", "override", "reject", "escalate")
STATUS_VALUES = {"recorded", "pending_review"}
SECRET_PATTERN = re.compile(
    r"[\"']?(api[_-]?key|token|secret|password)[\"']?\s*[:=]\s*[\"']?\S+",
    re.IGNORECASE,
)


class KnowledgeError(Exception):
    """Ошибка слоя знаний: код контракта, сообщение и HTTP-статус."""

    def __init__(self, code: str, message: str, http_status: int = 503):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = int(http_status)


def _require(condition: bool, message: str, code: str = "knowledge_corrupt") -> None:
    if not condition:
        raise KnowledgeError(code, message)


def _string(value: Any, name: str, code: str = "knowledge_corrupt") -> str:
    if not isinstance(value, str) or not value.strip():
        raise KnowledgeError(code, f"{name}: нужна непустая строка")
    return value


def _integer(value: Any, name: str, low: int, high: int, code: str = "knowledge_corrupt") -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise KnowledgeError(code, f"{name}: нужно целое число")
    if not low <= value <= high:
        raise KnowledgeError(code, f"{name}: значение {value} вне диапазона {low}..{high}")
    return value


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise KnowledgeError("knowledge_corrupt", f"{name}: нужен объект")
    return value


def find_secret_like(text: str) -> list[str]:
    """Ищет пары «ключ: значение»: слой знаний не должен хранить секреты."""
    return [match.group(0) for match in SECRET_PATTERN.finditer(text)]


def canonical_sha256(payload: Any) -> str:
    """Отпечаток JSON без зависимости от порядка ключей и пробелов."""
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class KnowledgeLayer:
    """Проверенный слой знаний. Один экземпляр на процесс."""

    def __init__(self, payload: Mapping[str, Any], raw_sha256: str, *, path: str | None = None):
        self.payload = dict(payload)
        self.digest = raw_sha256
        self.path = path
        expected = {
            "version",
            "contract_version",
            "built_for",
            "sources",
            "admissibility",
            "ownership",
            "authority",
            "hold_rules",
            "review",
        }
        missing = sorted(expected - set(payload))
        if missing:
            raise KnowledgeError("knowledge_corrupt", f"нет разделов знаний: {missing}")
        for key, expected_type in (
            ("sources", list),
            ("admissibility", list),
            ("hold_rules", list),
            ("built_for", Mapping),
            ("ownership", Mapping),
            ("authority", Mapping),
            ("review", Mapping),
        ):
            if not isinstance(payload[key], expected_type):
                raise KnowledgeError(
                    "knowledge_corrupt",
                    f"{key}: ожидался {'объект' if expected_type is Mapping else 'список'}, "
                    f"а пришло {type(payload[key]).__name__}",
                )
        for key in ("sources", "admissibility", "hold_rules"):
            if not all(isinstance(item, Mapping) for item in payload[key]):
                raise KnowledgeError("knowledge_corrupt", f"{key}: каждая запись должна быть объектом")
        self.version = str(payload["version"])
        self.contract_version = str(payload["contract_version"])
        self.built_for = dict(payload["built_for"])
        self._sources = {str(item["id"]): dict(item) for item in payload["sources"]}
        self._admissibility = [dict(item) for item in payload["admissibility"]]
        self._ownership = {str(key): dict(value) for key, value in payload["ownership"].items()}
        self._authority = {str(key): dict(value) for key, value in payload["authority"].items()}
        self._holds = [dict(item) for item in payload["hold_rules"]]
        self._review = dict(payload["review"])
        self._admissibility_sha256 = canonical_sha256(self._admissibility)
        self._hold_sha256 = canonical_sha256(self._holds)

    # --- загрузка и проверка ---------------------------------------------

    @classmethod
    def load(
        cls,
        path: str | Path = DEFAULT_KNOWLEDGE_PATH,
        *,
        expected_alpha: str | None = None,
        expected_dataset: str | None = None,
    ) -> "KnowledgeLayer":
        """Читает и проверяет файл знаний; битый файл не изображает рабочую версию."""
        knowledge_path = Path(path)
        try:
            raw = knowledge_path.read_bytes()
        except OSError as error:
            raise KnowledgeError("knowledge_unavailable", f"нет файла знаний {knowledge_path}") from error
        # Отпечаток знаний не зависит от перевода строк: иначе версия 1.0 на
        # Windows и в Linux имела бы разные digest при одинаковом содержании.
        raw = raw.replace(b"\r\n", b"\n")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise KnowledgeError("knowledge_corrupt", f"файл знаний не разбирается как JSON: {error}") from error
        if not isinstance(payload, dict):
            raise KnowledgeError("knowledge_corrupt", "файл знаний должен быть JSON-объектом")
        if find_secret_like(raw.decode("utf-8", errors="replace")):
            raise KnowledgeError("knowledge_corrupt", "в файле знаний найдено похожее на секрет значение")
        layer = cls(payload, hashlib.sha256(raw).hexdigest(), path=str(knowledge_path))
        layer._validate()
        if expected_alpha is not None and layer.built_for.get("alpha_version") != expected_alpha:
            raise KnowledgeError(
                "knowledge_mismatch",
                f"знания собраны для alpha {layer.built_for.get('alpha_version')}, а сервис {expected_alpha}",
            )
        if expected_dataset is not None and layer.built_for.get("dataset_version") != expected_dataset:
            raise KnowledgeError(
                "knowledge_mismatch",
                f"знания собраны для набора {layer.built_for.get('dataset_version')}, а артефакт {expected_dataset}",
            )
        return layer

    def _validate(self) -> None:
        expected = {
            "version",
            "contract_version",
            "built_for",
            "sources",
            "admissibility",
            "ownership",
            "authority",
            "hold_rules",
            "review",
        }
        missing = sorted(expected - set(self.payload))
        _require(not missing, f"нет разделов знаний: {missing}")
        unknown = sorted(set(self.payload) - expected)
        _require(not unknown, f"неизвестные разделы знаний: {unknown}")

        _string(self.payload["version"], "version")
        _string(self.payload["contract_version"], "contract_version")
        built_for = _mapping(self.payload["built_for"], "built_for")
        for key in ("alpha_version", "dataset_version", "taxonomy_version"):
            _string(built_for.get(key), f"built_for.{key}")

        sources = self.payload["sources"]
        _require(isinstance(sources, list) and sources, "sources: нужен непустой список")
        for index, item in enumerate(sources):
            _require(isinstance(item, Mapping), f"sources[{index}]: нужен объект")
            _string(item.get("id"), f"sources[{index}].id")
            _string(item.get("ref"), f"sources[{index}].ref")
            _string(item.get("note"), f"sources[{index}].note")
        _require(len(self._sources) == len(sources), "sources: идентификаторы повторяются")

        self._validate_admissibility()
        self._validate_review()
        self._validate_ownership()
        self._validate_authority()
        self._validate_holds()

    def _validate_admissibility(self) -> None:
        rules = self._admissibility
        _require(rules, "admissibility: нужно хотя бы одно правило")
        seen: set[str] = set()
        for index, rule in enumerate(rules):
            rule_id = _string(rule.get("rule_id"), f"admissibility[{index}].rule_id")
            _require(rule_id.startswith("K-ADM-"), f"{rule_id}: идентификатор должен начинаться с K-ADM-")
            _require(rule_id not in seen, f"{rule_id}: правило повторяется")
            seen.add(rule_id)
            field = _string(rule.get("field"), f"{rule_id}.field")
            _require(field in ADMISSIBILITY_FIELDS, f"{rule_id}: поле {field} не проверяется")
            op = _string(rule.get("op"), f"{rule_id}.op")
            _require(op in ADMISSIBILITY_OPS, f"{rule_id}: операция {op} неизвестна")
            allowed_fields = {
                "equals": {"rights_status", "synthetic"},
                "min_chars": {"description"},
                "in_taxonomy": {"labels"},
            }[op]
            _require(
                field in allowed_fields,
                f"{rule_id}: операция {op} не применяется к полю {field}",
            )
            _string(rule.get("reason"), f"{rule_id}.reason")
            source = _string(rule.get("source"), f"{rule_id}.source")
            _require(source in self._sources, f"{rule_id}: источник {source} не объявлен")
            if op == "equals":
                _require("value" in rule, f"{rule_id}: нужна value")
                if field == "synthetic":
                    _require(
                        isinstance(rule["value"], bool),
                        f"{rule_id}: для synthetic нужно true или false, а не {rule['value']!r}",
                    )
                else:
                    _require(
                        isinstance(rule["value"], str) and bool(rule["value"]),
                        f"{rule_id}: для {field} нужна непустая строка",
                    )
            elif op == "min_chars":
                _integer(rule.get("value"), f"{rule_id}.value", 1, 10_000)
            else:
                _require(rule.get("value") is None, f"{rule_id}: in_taxonomy не принимает value")

    def _validate_review(self) -> None:
        review = self._review
        expected = {
            "roles",
            "submitters",
            "approvers",
            "default_submitter",
            "self_approval",
            "reason_min_chars",
            "max_reason_chars",
            "patch_target_version",
            "statuses",
        }
        _require(set(review) == expected, f"review: нужны ровно ключи {sorted(expected)}")
        roles = review["roles"]
        _require(isinstance(roles, list) and roles, "review.roles: нужен непустой список")
        for role in roles:
            _string(role, "review.roles[]")
        _require(len(set(roles)) == len(roles), "review.roles: роли повторяются")
        for key in ("submitters", "approvers"):
            values = review[key]
            _require(isinstance(values, list) and values, f"review.{key}: нужен непустой список")
            _require(set(values) <= set(roles), f"review.{key}: роли вне review.roles")
        _require(
            not (set(review["submitters"]) & set(review["approvers"])),
            "review: роль не может одновременно подавать и утверждать",
        )
        _require(review["default_submitter"] in review["submitters"], "review.default_submitter вне submitters")
        _require(isinstance(review["self_approval"], bool), "review.self_approval: нужен bool")
        minimum = _integer(review["reason_min_chars"], "review.reason_min_chars", 1, 500)
        maximum = _integer(review["max_reason_chars"], "review.max_reason_chars", 1, 5000)
        _require(minimum <= maximum, "review: reason_min_chars больше max_reason_chars")
        _string(review["patch_target_version"], "review.patch_target_version")
        statuses = _mapping(review["statuses"], "review.statuses")
        _require(set(statuses) == set(REVIEW_ACTIONS), f"review.statuses: нужны действия {list(REVIEW_ACTIONS)}")
        for action, status in statuses.items():
            _require(status in STATUS_VALUES, f"review.statuses.{action}: статус {status} неизвестен")
        _require(statuses["accept"] == "recorded", "review.statuses.accept должен быть recorded")
        _require(statuses["reject"] == "recorded", "review.statuses.reject должен быть recorded")
        _require(statuses["override"] == "pending_review", "review.statuses.override должен быть pending_review")
        _require(statuses["escalate"] == "pending_review", "review.statuses.escalate должен быть pending_review")

    def _validate_ownership(self) -> None:
        expected = set(SERVICES)
        _require(
            set(self._ownership) == expected,
            f"ownership: нужны все услуги таксономии, нет {sorted(expected - set(self._ownership))}",
        )
        for service, block in self._ownership.items():
            _string(block.get("group"), f"ownership.{service}.group")
            _integer(block.get("sla_minutes"), f"ownership.{service}.sla_minutes", 1, 1440)
            role = _string(block.get("escalation_role"), f"ownership.{service}.escalation_role")
            _require(role in self._review["roles"], f"ownership.{service}: роль {role} не объявлена")
            source = _string(block.get("source"), f"ownership.{service}.source")
            _require(source in self._sources, f"ownership.{service}: источник {source} не объявлен")

    def _validate_authority(self) -> None:
        _require(set(self._authority) == set(AUTHORITY_LABELS), "authority: нужны severity, service, root_cause")
        for label, block in self._authority.items():
            kind = _string(block.get("authority"), f"authority.{label}.authority")
            _require(kind in AUTHORITY_KINDS, f"authority.{label}: вид {kind} неизвестен")
            _require(isinstance(block.get("requires_confirmation"), bool), f"authority.{label}: нужен bool")
            source = _string(block.get("source"), f"authority.{label}.source")
            _require(source in self._sources, f"authority.{label}: источник {source} не объявлен")
            measured = _mapping(block.get("measured"), f"authority.{label}.measured")
            _require(measured, f"authority.{label}.measured: нужны числа")
            for key, value in measured.items():
                if key == "basis":
                    _string(value, f"authority.{label}.measured.basis")
                elif key == "ref":
                    _require(value in self._sources, f"authority.{label}.measured.ref вне источников")
                elif key == "loso_f1_macro":
                    continue
                else:
                    _require(
                        isinstance(value, (int, float)) and not isinstance(value, bool),
                        f"authority.{label}.measured.{key}: нужно число",
                    )
            not_used = block.get("not_used_for")
            if not_used is not None:
                _require(isinstance(not_used, list), f"authority.{label}.not_used_for: нужен список")
                for item in not_used:
                    _string(item, f"authority.{label}.not_used_for[]")
        _require(
            self._authority["root_cause"]["authority"] == "advisory",
            "authority.root_cause: причина обязана быть advisory, иначе она снова начнёт назначать исполнителя",
        )

    def _validate_holds(self) -> None:
        _require(self._holds, "hold_rules: нужен хотя бы один случай удержания")
        seen: set[str] = set()
        for index, rule in enumerate(self._holds):
            rule_id = _string(rule.get("rule_id"), f"hold_rules[{index}].rule_id")
            _require(rule_id.startswith("K-HOLD-"), f"{rule_id}: идентификатор должен начинаться с K-HOLD-")
            _require(rule_id not in seen, f"{rule_id}: правило повторяется")
            seen.add(rule_id)
            when = _string(rule.get("when"), f"{rule_id}.when")
            kind, _, value = when.partition(":")
            _require(kind in {"status", "reason"}, f"{rule_id}: условие должно быть status:… или reason:…")
            _require(bool(value), f"{rule_id}: в условии нет значения")
            if kind == "status":
                _require(value in HOLD_TARGETS, f"{rule_id}: статус {value} не удерживается")
            role = _string(rule.get("role"), f"{rule_id}.role")
            _require(role in self._review["approvers"], f"{rule_id}: роль {role} не утверждающая")
            _integer(rule.get("sla_minutes"), f"{rule_id}.sla_minutes", 1, 1440)
            _string(rule.get("reason"), f"{rule_id}.reason")
        covered = {"reason:severity_from_classifier", "reason:service_split_vote", "reason:catalogue_filtered"}
        _require(
            covered <= {str(item["when"]) for item in self._holds},
            f"hold_rules: не покрыты измеренные причины {sorted(covered - {str(item['when']) for item in self._holds})}",
        )

    # --- применение -------------------------------------------------------

    def admissible(self, card: Mapping[str, Any]) -> dict[str, Any]:
        """Проверяет карточку по правилам допуска.

        Возвращает «допущена, выполненные правила, нарушенные правила».
        Отсутствующее поле прав или синтетики считается нарушением: артефакт без
        происхождения нельзя проверить на запросе, и «верю сборке» здесь было бы
        тем же fail-open, от которого защищает второе правило.
        """
        passed: list[str] = []
        failed: list[str] = []
        for rule in self._admissibility:
            rule_id = str(rule["rule_id"])
            field = str(rule["field"])
            op = str(rule["op"])
            if field == "labels":
                valid = (
                    str(card.get("service")) in SERVICES
                    and str(card.get("root_cause")) in ROOT_CAUSES
                    and str(card.get("severity")) in SEVERITIES
                )
            elif op == "equals":
                expected = rule["value"]
                actual = card.get(field)
                if isinstance(expected, bool):
                    valid = actual is expected
                else:
                    valid = actual == expected
            elif op == "min_chars":
                description = card.get(field)
                valid = isinstance(description, str) and len(description) >= int(rule["value"])
            else:  # pragma: no cover - схема не пропустит другую операцию
                valid = False
            (passed if valid else failed).append(rule_id)
        return {"admitted": not failed, "passed": passed, "failed": failed}

    def ownership_for(self, service: str | None) -> dict[str, Any]:
        """Группа, SLA и роль эскалации; без услуги маршрут уходит инцидент-менеджеру."""
        block = self._ownership.get(str(service)) if service else None
        if block is None:
            return {
                "group": None,
                "assignee_role": self._review["approvers"][0],
                "escalation_role": self._review["approvers"][0],
                "sla_minutes": None,
                "basis": "no_service_label",
            }
        return {
            "group": block["group"],
            "assignee_role": self._review["default_submitter"],
            "escalation_role": block["escalation_role"],
            "sla_minutes": int(block["sla_minutes"]),
            "basis": "ownership_map",
            "source": block["source"],
        }

    def authority_for(self, label: str) -> dict[str, Any]:
        """Полномочия одной метки в компактном виде: что и кто подтверждает."""
        block = self._authority[label]
        compact = {
            "authority": block["authority"],
            "requires_confirmation": bool(block["requires_confirmation"]),
            "source": block["source"],
            "measured": dict(block["measured"]),
        }
        if block.get("not_used_for"):
            compact["not_used_for"] = list(block["not_used_for"])
        return compact

    def hold_reasons(self, status: str, reasons: Sequence[str]) -> list[dict[str, Any]]:
        """Правила удержания, сработавшие на этом ответе, с ролью и SLA."""
        wanted: set[str] = set()
        for rule in self._holds:
            kind, _, value = str(rule["when"]).partition(":")
            if kind == "status" and value == status:
                wanted.add(str(rule["rule_id"]))
            if kind == "reason" and value in set(reasons):
                wanted.add(str(rule["rule_id"]))
        return [
            {
                "rule_id": str(rule["rule_id"]),
                "reason": str(rule["reason"]),
                "role": str(rule["role"]),
                "sla_minutes": int(rule["sla_minutes"]),
            }
            for rule in self._holds
            if str(rule["rule_id"]) in wanted
        ]

    def status_for_action(self, action: str) -> str:
        """Статус события обратной связи: записано или ждёт рассмотрения."""
        ok = action in self._review["statuses"]
        _require(ok, f"действие {action} не описано в знаниях", code="invalid_action")
        return str(self._review["statuses"][action])

    @property
    def submitters(self) -> list[str]:
        return list(self._review["submitters"])

    @property
    def approvers(self) -> list[str]:
        return list(self._review["approvers"])

    @property
    def roles(self) -> list[str]:
        return list(self._review["roles"])

    @property
    def default_submitter(self) -> str:
        return str(self._review["default_submitter"])

    @property
    def patch_target_version(self) -> str:
        return str(self._review["patch_target_version"])

    @property
    def self_approval(self) -> bool:
        return bool(self._review["self_approval"])

    @property
    def reason_min_chars(self) -> int:
        return int(self._review["reason_min_chars"])

    @property
    def reason_max_chars(self) -> int:
        return int(self._review["max_reason_chars"])

    def review_policy(self) -> dict[str, Any]:
        """Политика рассмотрения без изменений: её читает журнал обратной связи."""
        return dict(self._review)

    @property
    def rule_ids(self) -> list[str]:
        """Проверенные идентификаторы правил допуска: их видят ответ и отчёт."""
        return [str(rule["rule_id"]) for rule in self._admissibility]

    def review_block(self) -> dict[str, Any]:
        """Что ответ говорит о полномочиях человека, без привязки к конкретному запросу."""
        return {
            "submitter_roles": self.submitters,
            "approver_roles": self.approvers,
            "approval_required_for": ["override", "escalate"],
            "self_approval": self.self_approval,
            "patch_target_version": self.patch_target_version,
        }

    def digest_block(self) -> dict[str, Any]:
        """Версия и отпечатки: по ним видно, какая версия знаний дала ответ."""
        return {
            "version": self.version,
            "contract_version": self.contract_version,
            "digest": self.digest,
            "admissibility_sha256": self._admissibility_sha256,
            "hold_rules_sha256": self._hold_sha256,
            "sources": sorted(self._sources),
        }

    def summary(self) -> dict[str, Any]:
        """Краткая сводка для `/health` и отчёта."""
        return {
            "version": self.version,
            "contract_version": self.contract_version,
            "digest": self.digest,
            "path": self.path,
            "built_for": dict(self.built_for),
            "counts": {
                "sources": len(self._sources),
                "admissibility_rules": len(self._admissibility),
                "services": len(self._ownership),
                "hold_rules": len(self._holds),
            },
            "roles": {"submitters": self.submitters, "approvers": self.approvers},
        }

    def describe(self) -> dict[str, Any]:
        """Полное описание правил: используется генератором документов."""
        return {
            "version": self.version,
            "contract_version": self.contract_version,
            "digest": self.digest,
            "sources": [dict(item) for item in self.payload["sources"]],
            "admissibility": [
                {
                    "rule_id": rule["rule_id"],
                    "field": rule["field"],
                    "op": rule["op"],
                    "value": rule["value"],
                    "source": rule["source"],
                    "reason": rule["reason"],
                }
                for rule in self._admissibility
            ],
            "ownership": {key: dict(value) for key, value in self._ownership.items()},
            "authority": {key: self.authority_for(key) for key in self._authority},
            "hold_rules": [dict(item) for item in self._holds],
            "review": dict(self._review),
        }
