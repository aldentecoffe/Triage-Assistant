"""Журнал обратной связи и очередь рассмотрения (human-in-the-loop, ЛР 12).

Два файла, оба только дописываются:

* `feedback.jsonl` — действия инженера по выданному ответу;
* `review_events.jsonl` — решения ответственного по элементу очереди.

Состояние элемента не хранится отдельно, а сводится из событий. Поэтому очередь
переживает перезапуск процесса (в отличие от памятки `request_id`, которая
живёт в памяти), а история решений не переписывается: исправлять ответы задним
числом нельзя.

Сырые события не становятся обучающими метками. Одобренная правка попадает в
файл изменений версии набора (`export_patch`) с пометкой `applied: false`;
сборка артефакта этот файл не читает, поэтому модель меняется только после
отдельной пересборки на новой версии данных.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

RECORD_VERSION = "2.0"
FEEDBACK_KIND = "feedback"
REVIEW_KIND = "review"
ACTIONS = ("accept", "override", "reject", "escalate")
DECISIONS = ("approve", "reject")
TERMINAL = {"approved", "rejected"}
INCIDENT_ID_PATTERN = re.compile(r"^[A-Z]{1,4}[-_]?\d{3,12}$")


class ReviewError(Exception):
    """Ошибка журнала или очереди: код контракта, сообщение и HTTP-статус."""

    def __init__(self, code: str, message: str, http_status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = int(http_status)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def canonical_text(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(payload: Any) -> str:
    return hashlib.sha256(canonical_text(payload).encode("utf-8")).hexdigest()


def item_id_for(
    request_id: str,
    action: str,
    proposed: Mapping[str, str] | None,
    knowledge_version: str,
    *,
    incident_id: str | None = None,
    actor: str | None = None,
) -> str:
    """Идентификатор элемента выводится из содержания предложения.

    В отпечаток входят объект ITSM и автор: иначе повторная подача с тем же
    `request_id`, но другим объектом или автором переписала бы уже одобренную
    правку и подпись ответственного под ней.
    """
    payload = {
        "request_id": str(request_id),
        "action": str(action),
        "proposed": dict(proposed or {}),
        "knowledge_version": str(knowledge_version),
        "incident_id": str(incident_id or ""),
        "actor": str(actor or ""),
    }
    return "rv_" + _digest(payload)[:12]


def event_id_for(item_id: str, received_at: str) -> str:
    return "fb_" + _digest({"item_id": item_id, "received_at": received_at})[:12]


def validate_incident_id(value: Any) -> str | None:
    """ID объекта — существующий идентификатор карточки вида I000123 или ничего."""
    if value is None:
        return None
    if not isinstance(value, str) or not INCIDENT_ID_PATTERN.match(value):
        raise ReviewError("incident_id_invalid", "incident_id: ожидается идентификатор вида I000123", 422)
    return value


class ReviewStore:
    """Дописывающий журнал и свёртка состояний очереди."""

    def __init__(
        self,
        feedback_path: str | Path,
        review_path: str | Path | None = None,
        *,
        policy: Mapping[str, Any],
        parent_version: str | None = None,
    ):
        self.feedback_path = Path(feedback_path)
        self.review_path = Path(review_path) if review_path else self.feedback_path.parent / "review_events.jsonl"
        self._lock = threading.RLock()
        self.roles = list(policy["roles"])
        self.submitters = list(policy["submitters"])
        self.approvers = list(policy["approvers"])
        self.self_approval = bool(policy["self_approval"])
        self.reason_min = int(policy["reason_min_chars"])
        self.reason_max = int(policy["max_reason_chars"])
        self.statuses = dict(policy["statuses"])
        self.patch_target_version = str(policy["patch_target_version"])
        self.parent_version = str(parent_version or "1.1")

    # --- чтение -----------------------------------------------------------

    def _read(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        records: list[dict[str, Any]] = []
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as error:
            raise ReviewError("review_store_unavailable", f"журнал не читается: {error}", 503) from error
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ReviewError(
                    "review_store_corrupt",
                    f"{path.name}, строка {number}: не разбирается как JSON ({error.msg})",
                    503,
                ) from error
            if not isinstance(record, dict):
                raise ReviewError("review_store_corrupt", f"{path.name}, строка {number}: ожидался объект", 503)
            records.append(record)
        return records

    @staticmethod
    def _is_legacy(record: Mapping[str, Any]) -> bool:
        """Запись формата 1.0 (ЛР 11): без kind, event_id и actor."""
        return "kind" not in record and "decision" in record

    def feedback_events(self) -> list[dict[str, Any]]:
        return self._read(self.feedback_path)

    def review_events(self) -> list[dict[str, Any]]:
        return self._read(self.review_path)

    def _feedback_items(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for record in self.feedback_events():
            if self._is_legacy(record):
                decision = record.get("decision") or {}
                items.append(
                    {
                        "item_id": None,
                        "state": "recorded",
                        "record_version": "1.0",
                        "request_id": record.get("request_id"),
                        "incident_id": None,
                        "actor": None,
                        "actor_role": None,
                        "action": decision.get("action"),
                        "proposed": decision.get("proposed"),
                        "note": decision.get("note"),
                        "received_at": record.get("received_at"),
                        "prediction": record.get("prediction"),
                        "knowledge": None,
                        "review": None,
                    }
                )
                continue
            review = record.get("review") if isinstance(record.get("review"), Mapping) else None
            items.append(
                {
                    "event_id": record.get("event_id"),
                    "item_id": record.get("item_id"),
                    "state": record.get("status", "recorded"),
                    "record_version": record.get("record_version", RECORD_VERSION),
                    "request_id": record.get("request_id"),
                    "incident_id": record.get("incident_id"),
                    "actor": record.get("actor"),
                    "actor_role": record.get("actor_role"),
                    "action": record.get("action"),
                    "proposed": record.get("proposed"),
                    "note": record.get("note"),
                    "received_at": record.get("received_at"),
                    "prediction": record.get("prediction"),
                    "knowledge": record.get("knowledge"),
                    "review": dict(review) if review else None,
                }
            )
        return items

    def items(self, state: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        """Свёртка: событие инженера плюс последнее решение по нему."""
        with self._lock:
            merged: dict[str, dict[str, Any]] = {}
            for position, item in enumerate(self._feedback_items()):
                key = item["item_id"] or f"fb:{item.get('received_at') or position}:{position}"
                if key in merged:
                    # Первое событие с этим item_id — оригинал предложения.
                    # Последующие копии не переписывают объект, автора и метки:
                    # иначе уже одобренную правку можно перенацелить.
                    continue
                merged[key] = item
            for event in self.review_events():
                item_id = event.get("item_id")
                if item_id not in merged:
                    continue
                merged[item_id]["state"] = event.get("to_state", merged[item_id]["state"])
                merged[item_id]["review"] = {
                    "review_id": event.get("review_id"),
                    "action": event.get("action"),
                    "actor": event.get("actor"),
                    "actor_role": event.get("actor_role"),
                    "reason": event.get("reason"),
                    "received_at": event.get("received_at"),
                }
            ordered = list(merged.values())
            if state is not None:
                ordered = [item for item in ordered if item["state"] == state]
            if limit is not None:
                if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
                    raise ReviewError("invalid_limit", "limit: нужно целое число не меньше 1", 422)
                ordered = ordered[-limit:]
            return ordered

    def item(self, item_id: str) -> dict[str, Any]:
        for item in self.items():
            if item["item_id"] == item_id:
                return item
        raise ReviewError("review_not_found", f"элемент {item_id} не найден в журнале", 404)

    def counts(self) -> dict[str, int]:
        totals: dict[str, int] = {"recorded": 0, "pending_review": 0, "approved": 0, "rejected": 0}
        for item in self.items():
            state = str(item["state"])
            totals[state] = totals.get(state, 0) + 1
        return totals

    # --- запись -----------------------------------------------------------

    def _append(self, path: Path, event: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event, ensure_ascii=False, allow_nan=False)
        try:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError as error:
            raise ReviewError("review_store_unavailable", f"журнал недоступен для записи: {error}", 503) from error

    def record_feedback(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Дописывает событие инженера; статус берётся из политики знаний."""
        request_id = str(payload["request_id"])
        action = str(payload["action"])
        if action not in ACTIONS:
            raise ReviewError("invalid_action", f"action должна быть одной из {list(ACTIONS)}", 422)
        status = str(self.statuses[action])
        proposed = dict(payload.get("proposed") or {}) or None
        actor = payload.get("actor")
        actor_role = payload.get("actor_role")
        incident_id = validate_incident_id(payload.get("incident_id"))
        if status == "pending_review":
            if not actor or not actor_role:
                raise ReviewError(
                    "actor_required",
                    "для правки и эскалации нужны actor и actor_role: у элемента очереди должен быть автор",
                    422,
                )
            if str(actor_role) not in self.submitters:
                raise ReviewError(
                    "role_forbidden",
                    f"роль {actor_role} не может подавать правку; разрешены {self.submitters}",
                    403,
                )
        else:
            if actor_role is None:
                actor_role = self.submitters[0]
            elif str(actor_role) not in self.roles:
                raise ReviewError("role_forbidden", f"роль {actor_role} не объявлена в знаниях", 403)
            actor = actor or "anonymous"

        received_at = utc_now()
        item_id = item_id_for(
            request_id,
            action,
            proposed,
            str(payload.get("knowledge_version") or ""),
            incident_id=incident_id,
            actor=actor,
        )
        if status == "recorded":
            item_id = None
        event = {
            "kind": FEEDBACK_KIND,
            "record_version": RECORD_VERSION,
            "event_id": event_id_for(str(item_id or request_id), received_at),
            "item_id": item_id,
            "request_id": request_id,
            "incident_id": incident_id,
            "received_at": received_at,
            "actor": str(actor),
            "actor_role": str(actor_role),
            "action": action,
            "status": status,
            "proposed": proposed,
            "note": payload.get("note"),
            "request_hash": payload.get("request_hash"),
            "prediction": payload.get("prediction"),
            "model_versions": payload.get("model_versions"),
            "knowledge": payload.get("knowledge"),
            "latency_ms": payload.get("latency_ms"),
            "model_updated": False,
            "data_version_changed": False,
        }
        with self._lock:
            self._append(self.feedback_path, event)
        return event

    def decide(self, item_id: str, *, action: str, actor: str, actor_role: str, reason: str) -> tuple[dict[str, Any], bool]:
        """Решение ответственного: approve или reject с причиной.

        Повтор с тем же payload идемпотентен, другое решение по закрытому
        элементу отклоняется. Автор предложения не может утвердить его сам.
        Чтение состояния и запись события идут под одной блокировкой: иначе два
        одновременных решения прошли бы проверку «элемент ещё открыт» оба.
        """
        if action not in DECISIONS:
            raise ReviewError("review_action_invalid", f"action должна быть одной из {list(DECISIONS)}", 422)
        if str(actor_role) not in self.approvers:
            raise ReviewError(
                "review_role_forbidden",
                f"роль {actor_role} не может утверждать; разрешены {self.approvers}",
                403,
            )
        if not isinstance(actor, str) or not actor.strip():
            raise ReviewError("actor_required", "нужен actor строкой", 422)

        with self._lock:
            item = self.item(item_id)
            previous = item.get("review") or {}
            if item["state"] in TERMINAL:
                if (
                    previous.get("action") == action
                    and previous.get("actor") == actor
                    and previous.get("reason") == (reason.strip() if isinstance(reason, str) else "")
                ):
                    return item, True
                raise ReviewError(
                    "review_transition_forbidden",
                    f"элемент уже закрыт решением {previous.get('action')!r}",
                    409,
                )
            if item["state"] != "pending_review":
                raise ReviewError(
                    "review_transition_forbidden",
                    f"по элементу в состоянии {item['state']!r} решение не принимается",
                    409,
                )
            if not self.self_approval and item.get("actor") == actor:
                raise ReviewError(
                    "review_self_approval",
                    "автор предложения не может утвердить его сам: нужен другой ответственный",
                    403,
                )
            reason_text = reason.strip() if isinstance(reason, str) else ""
            if len(reason_text) < self.reason_min:
                raise ReviewError(
                    "review_reason_required",
                    f"причина решения нужна и должна быть не короче {self.reason_min} символов",
                    422,
                )
            if len(reason_text) > self.reason_max:
                raise ReviewError("review_reason_too_long", f"причина длиннее {self.reason_max} символов", 422)

            to_state = "approved" if action == "approve" else "rejected"
            received_at = utc_now()
            event = {
                "kind": REVIEW_KIND,
                "record_version": RECORD_VERSION,
                "review_id": "rw_" + _digest({"item_id": item_id, "received_at": received_at})[:12],
                "item_id": item_id,
                "received_at": received_at,
                "action": action,
                "actor": actor,
                "actor_role": str(actor_role),
                "reason": reason_text,
                "from_state": item["state"],
                "to_state": to_state,
                "applied_to_dataset": False,
                "model_updated": False,
            }
            self._append(self.review_path, event)
            updated = self.item(item_id)
        return updated, False

    # --- выпуск изменений -------------------------------------------------

    def export_patch(self, path: str | Path, *, target_version: str | None = None) -> dict[str, Any]:
        """Пишет кандидата в версию набора: правки одобрены, данные не тронуты."""
        target = str(target_version or self.patch_target_version)
        entries: list[dict[str, Any]] = []
        disputed: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        approved = 0
        for item in self.items(state="approved"):
            approved += 1
            review = item.get("review") or {}
            if not item.get("incident_id"):
                skipped.append({"item_id": item["item_id"], "reason": "no_object_id"})
                continue
            if item["action"] == "escalate":
                disputed.append(
                    {
                        "incident_id": item.get("incident_id"),
                        "item_id": item["item_id"],
                        "request_id": item.get("request_id"),
                        "approved_by": review.get("actor"),
                        "approved_at": review.get("received_at"),
                        "reason": review.get("reason"),
                    }
                )
                continue
            proposed = item.get("proposed") or {}
            prediction = item.get("prediction") or {}
            changed = 0
            for field, value in sorted(proposed.items()):
                before = prediction.get(field)
                if before == value:
                    continue
                changed += 1
                entries.append(
                    {
                        "incident_id": item["incident_id"],
                        "field": field,
                        "from": before,
                        "to": value,
                        "item_id": item["item_id"],
                        "request_id": item.get("request_id"),
                        "approved_by": review.get("actor"),
                        "approved_at": review.get("received_at"),
                        "knowledge_version": (item.get("knowledge") or {}).get("version"),
                    }
                )
            if changed == 0:
                skipped.append({"item_id": item["item_id"], "reason": "no_change"})

        # Две одобренные правки одного поля одной карточки не должны попасть в
        # версию двумя противоречащими строками: такая пара уходит в skipped,
        # а конфликт перечисляется отдельно, чтобы куратор его увидел.
        conflicts: list[dict[str, Any]] = []
        if entries:
            grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for entry in entries:
                grouped.setdefault((str(entry["incident_id"]), str(entry["field"])), []).append(entry)
            kept: list[dict[str, Any]] = []
            for (incident_id, field), group in grouped.items():
                values = sorted({str(entry["to"]) for entry in group})
                if len(values) > 1:
                    conflicts.append(
                        {
                            "incident_id": incident_id,
                            "field": field,
                            "values": values,
                            "item_ids": [entry["item_id"] for entry in group],
                            "reason": "conflicting_edits",
                        }
                    )
                    skipped.extend(
                        {"item_id": entry["item_id"], "reason": "conflicting_edits"} for entry in group
                    )
                else:
                    kept.append(group[0])
                    skipped.extend({"item_id": entry["item_id"], "reason": "duplicate_edit"} for entry in group[1:])
            entries = kept

        payload = {
            "patch_version": "1.0",
            "target_dataset_version": target,
            "parent_dataset_version": self.parent_version,
            "applied": False,
            "generated_at": utc_now(),
            "source_journal_sha256": self._journal_sha256(),
            "entries": entries,
            "disputed": disputed,
            "skipped": skipped,
            "conflicts": conflicts,
            "counts": {
                "approved_items": approved,
                "entries": len(entries),
                "disputed": len(disputed),
                "skipped": len(skipped),
            },
        }
        payload["patch_sha256"] = _digest({key: value for key, value in payload.items() if key != "patch_sha256"})
        patch_path = Path(path)
        patch_path.parent.mkdir(parents=True, exist_ok=True)
        patch_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return payload

    def _journal_sha256(self) -> str | None:
        if not self.feedback_path.exists():
            return None
        return hashlib.sha256(self.feedback_path.read_bytes()).hexdigest()
