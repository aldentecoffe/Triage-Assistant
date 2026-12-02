# Дополнение к контракту: версия 1.1

Контракт alpha вырос с 1.0 до 1.1. Артефакт модели остался версии 1.0: индекс,
метки и `build_id` не пересобирались, иначе опубликованные числа ЛР 10–11
перестали бы относиться к работающему сервису. Версия контракта — отдельное поле
ответа `contract_version`. Версия знаний — `knowledge.version` (сейчас 1.0) и
`knowledge.digest`.

Исходный контракт 1.0 лежит в `docs/lab11/contract.md`; здесь только отличия.

## Новые маршруты

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/review/queue?limit=50` | очередь `pending_review` |
| GET | `/review/{item_id}` | элемент, предложение, история решения |
| POST | `/review/{item_id}` | `approve` или `reject` с причиной |

`POST /review/{item_id}` принимает JSON: `action` (`approve` или `reject`),
`actor`, `actor_role`, `reason`. Остальные поля запрещены (`422 unexpected_field`).

## Новые поля ответа /predict

| Поле | Тип | Смысл |
|---|---|---|
| `contract_version` | string | `1.1` |
| `knowledge.version`, `knowledge.digest` | string | версия и отпечаток файла знаний |
| `knowledge.admissibility` | object | политика, список правил, сколько карточек проверено и отсечено |
| `knowledge.authority` | object | полномочие каждой метки, источник и измеренное значение |
| `routing.group`, `assignee_role`, `escalation_role`, `sla_minutes` | смешанные | маршрут по метке услуги |
| `routing.released`, `routing.basis`, `routing.hold_reasons` | bool, string, list | выпущен ли ответ и почему удержан |
| `review.priority`, `review.reasons` | string, list | блокирует ли удержание маршрут и почему |
| `review.submitter_roles`, `review.approver_roles`, `review.self_approval` | list, bool | полномочия очереди |
| `review.patch_target_version` | string | версия набора, для которой собирается кандидат |
| `service.votes` | list | раскладка голосов по услугам |
| `service.authority`, `service.source` | string | чем объясняется метка |
| `root_cause.authority`, `root_cause.source` | string | `advisory`, `classifier` |
| `severity.authority` | string | `rule_confirm` |
| `similar_incidents[].source` | object | набор, права, синтетика, правила допуска, где проверено |

Новых значений `status` у `/predict` нет: по-прежнему `ok`, `no_matches`,
`fallback`. Удержание видно в `routing`, а не в статусе, потому что ответ с
метками остаётся ответом.

## Изменения /feedback

| Поле | Изменение |
|---|---|
| `action` | добавлено `escalate`; допустимы `accept`, `reject`, `override`, `escalate` |
| `actor` | новое, необязательное; обязательно для `override` и `escalate` |
| `actor_role` | новое, необязательное; значения из `review.roles` |
| `incident_id` | новое, необязательное; номер обращения ITSM вида `I900001` или `INC0012345` |
| `proposed` | теперь только для `override`; для остальных действий даёт `422 proposed_not_allowed` |

Статусы изменились:

- `override` и `escalate` дают `pending_review`, а не `recorded`;
- `accept` и `reject` дают `recorded`;
- в ответе появились `item_id`, `actor_role`, `model_updated: false`,
  `data_version_changed: false`.

## Изменения смысла, которые надо прочитать

1. `override` больше не «записано». Правка ждёт решения ответственного. Клиент,
   который считал `status == "recorded"` признаком успеха, увидит новый статус.
2. **Причина переименована.** `root_cause_always_review` стал
   `root_cause_advisory`: причина не «всегда на проверке», она рекомендательная и
   не выбирает маршрут.
3. **Новые коды причин.** `service_split_vote` остался, добавились
   `root_cause_advisory`, `catalogue_filtered`. Клиент, который считал список
   закрытым, должен их допускать.
4. `proposed` при `accept` и `reject` отвергается: раньше он принимался молча и
   никуда не шёл.
5. `service.votes` считается по трём карточкам, которые видит инженер. Вес —
   сумма косинусов, `support` — доля; сумма `support` равна 1,0 с точностью до
   округления до шестого знака.

## Коды ошибок

| Код | HTTP | Когда |
|---|---|---|
| `knowledge_unavailable` | 503 | нет файла знаний |
| `knowledge_corrupt` | 503 | файл не разбирается, не проходит схему или содержит секрет |
| `knowledge_mismatch` | 503 | знания собраны под другую версию alpha или набора |
| `invalid_limit` | 422 | `limit` очереди не целое или вне 1…500 |
| `actor_required` | 422 | нет `actor` или `actor_role` там, где они обязательны |
| `role_forbidden` | 403 | роль не может подавать правку или не объявлена |
| `proposed_required` | 422 | `override` без новых меток |
| `proposed_not_allowed` | 422 | `proposed` у действия, которое не правит метки |
| `incident_id_invalid` | 422 | номер обращения не по формату |
| `review_not_found` | 404 | элемент не найден |
| `review_role_forbidden` | 403 | роль не может утверждать |
| `review_self_approval` | 403 | автор предложения утверждает его сам |
| `review_reason_required` | 422 | причины нет или она короче 10 символов |
| `review_reason_too_long` | 422 | причина длиннее 500 символов |
| `review_action_invalid` | 422 | действие не `approve` и не `reject` |
| `review_transition_forbidden` | 409 | элемент уже закрыт другим решением |
| `review_store_unavailable` | 503 | журнал не читается или не пишется |
| `review_store_corrupt` | 503 | строка журнала не разбирается |

`/health` при испорченном журнале остаётся доступным и отвечает `200` со
`status: degraded` и `review.error`. Иначе оператор видел бы `500` и не мог бы
отличить смерть сервиса от испорченного журнала; очереди в этом состоянии
отдают `503`, потому что не могут показать данные.

Остальные коды — из контракта 1.0, они не менялись.

## Совместимость и одна техническая правка

Клиент, который читал только метки и `request_id`, продолжает работать. Клиент,
который сравнивал точный набор полей, увидит новые ключи; клиент, который ждал
`recorded` на `override`, должен быть обновлён.

Индекс пересобран один раз, чтобы каждая карточка несла `rights_status` и
`synthetic`: без них правило допуска на запросе проверить нельзя. `build_id`
остался прежним (`82a000d2…`), потому что конфигурация, словарь и объём каталога
не менялись; ответы на те же запросы не изменились. Артефакт, собранный до ЛР 12
и не содержащий этих полей, сервис не загружает (`503 artefact_corrupt`): это
осознанная несовместимость, а не тихий пропуск проверки.

Отдельная правка в ядре: отпечаток конфигурации теперь считается по тексту с
переводами строк LF. Раньше один и тот же `config/alpha.json` давал разный
`config_sha256` на Windows (CRLF) и в Linux (LF), а значит и разный `build_id`.
Из-за этого тест «отчёты соответствуют конфигу» падал на чистом checkout в
Windows. Отчёты в `docs/lab11/results/` пересобраны на действующем коде: 31
случай вместо 19, статус `override` — `pending_review`; `build_report.json`
обновлён вместе с пересборкой индекса. Замороженный архив ЛР 11 не менялся.
