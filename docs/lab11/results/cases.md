# Сложные случаи alpha (контракт 1.1)

Таблица собрана командой `python src/alpha_api.py examples`: ожидание задано в коде
(`src/alpha_api.py`, `CASES`), факт — ответ ASGI-приложения на этот запрос. Полный
машиночитаемый прогон с телами ответов лежит в `results/cases_results.json`,
примеры запросов и ответов — в `results/api_examples.json`.

Итог прогона: 31 из 31 случаев совпали.

| Случай | Вход | Ожидание | Факт | Итог | Основание |
|---|---|---|---|---|---|
| `normal` | {"title": "Не открывается карточка клиента в BSS", "description": "После обновления интеграции BSS с CRM карточка клиента не открывается, операторы не могут оформить зак… | HTTP 200, status="ok", severity.label="P2", severity.basis="impact_phrase", human_decision_required=true | HTTP 200, status ok, severity P2, service bss, root_cause capacity, похожих 3 | совпало | Обычный сценарий: в тексте есть фраза последствия из таблицы |
| `rule_miss` | {"title": "Личный кабинет отвечает дольше минуты", "description": "После вечернего релиза часть запросов к API заказов завершается ошибкой 504, задержка выросла до 30 се… | HTTP 200, status="ok", severity.basis="classifier", severity.requires_review=true | HTTP 200, status ok, severity P3, service database, root_cause capacity, похожих 3 | совпало | Фразы последствия нет: критичность берётся у классификатора и помечается |
| `english_phrase` | {"title": "BSS order flow is down", "description": "In BSS operators cannot place orders for a new tariff; the client card does not open and part of the requests are pro… | HTTP 200, status="ok", severity.label="P2", severity.basis="impact_phrase" | HTTP 200, status ok, severity P2, service transport, root_cause capacity, похожих 3 | совпало | Английская фраза последствия находится в той же таблице |
| `unknown_language` | {"description": "Şebeke düğümü arıza veriyor, hizmetler kullanılamıyor, ekip bilgilendirildi ve yedek hat devreye alınıyor."} | HTTP 200, status="no_matches", similar_incidents=[] | HTTP 200, status no_matches, похожих 0 | совпало | Неизвестный язык: ни одного слова в словаре train |
| `empty` | {"description": " "} | HTTP 422, description_required | HTTP 422, description_required | совпало | Пустая строка после удаления пробелов — ошибка входа, а не пустой ответ |
| `too_short` | {"description": "сеть упала"} | HTTP 422, too_short | HTTP 422, too_short | совпало | Меньше пяти слов: модель не на чем строить ответ |
| `too_long` | {"description": "сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сбой сб… | HTTP 413, too_long | HTTP 413, too_long | совпало | Текст больше 4 000 символов не обрезается молча |
| `bad_type` | {"description": 42} | HTTP 422, field_must_be_string | HTTP 422, field_must_be_string | совпало | Число вместо строки — неверный тип поля |
| `array_body` | [] | HTTP 400, object_required | HTTP 400, object_required | совпало | Массив вместо объекта: контракт описывает объект |
| `unexpected_field` | {"description": "сеть оператора отвечает медленно на запросы регистрации", "priority": 1} | HTTP 422, unexpected_field | HTTP 422, unexpected_field | совпало | Лишнее поле запрещено: иначе клиент думает, что оно учитывается |
| `invalid_json` | <1 байт, application/json> | HTTP 400, invalid_json | HTTP 400, invalid_json | совпало | Тело не разбирается как JSON |
| `wrong_content_type` | <24 байт, text/plain> | HTTP 415, unsupported_media_type | HTTP 415, unsupported_media_type | совпало | Неверный Content-Type: тело не считается JSON |
| `body_too_large` | <70000 байт, application/json> | HTTP 413, body_too_large | HTTP 413, body_too_large | совпало | Тело больше лимита отклоняется до разбора |
| `unknown_path` | GET /search | HTTP 404, not_found | HTTP 404, not_found | совпало | Неизвестный путь возвращает 404, а не пустой ответ поиска |
| `fallback` | {"title": "Не открывается карточка клиента в BSS", "description": "После обновления интеграции BSS с CRM карточка клиента не открывается, операторы не могут оформить зак… | HTTP 200, status="fallback" | HTTP 200, status fallback, похожих 3 | совпало | Файл меток недоступен: top-3 работает, метки пустые, статус fallback |
| `feedback_override` | {"request_id": "ab9b1cedfc55410a950c02e82021bcc0", "action": "override", "proposed": {"severity": "P3"}, "note": "проверено вручную", "actor": "sre_demo", "actor_role": … | HTTP 200 | HTTP 200, status pending_review | совпало | Обратная связь: правка и эскалация уходят в очередь, остальное пишется как решение инженера |
| `feedback_override_without_actor` | {"request_id": "ab9b1cedfc55410a950c02e82021bcc0", "action": "override", "proposed": {"severity": "P3"}} | HTTP 422, actor_required | HTTP 422, actor_required | совпало | Обратная связь: правка и эскалация уходят в очередь, остальное пишется как решение инженера |
| `feedback_override_without_proposed` | {"request_id": "ab9b1cedfc55410a950c02e82021bcc0", "action": "override", "actor": "sre_demo", "actor_role": "on_call_engineer"} | HTTP 422, proposed_required | HTTP 422, proposed_required | совпало | Обратная связь: правка и эскалация уходят в очередь, остальное пишется как решение инженера |
| `feedback_proposed_on_accept` | {"request_id": "ab9b1cedfc55410a950c02e82021bcc0", "action": "accept", "proposed": {"service": "billing"}, "actor": "sre_demo", "actor_role": "on_call_engineer"} | HTTP 422, proposed_not_allowed | HTTP 422, proposed_not_allowed | совпало | Обратная связь: правка и эскалация уходят в очередь, остальное пишется как решение инженера |
| `feedback_unknown_id` | {"request_id": "00000000000000000000000000000000", "action": "accept"} | HTTP 404, unknown_request_id | HTTP 404, unknown_request_id | совпало | Обратная связь: правка и эскалация уходят в очередь, остальное пишется как решение инженера |
| `feedback_invalid_action` | {"request_id": "ab9b1cedfc55410a950c02e82021bcc0", "action": "approve"} | HTTP 422, invalid_action | HTTP 422, invalid_action | совпало | Обратная связь: правка и эскалация уходят в очередь, остальное пишется как решение инженера |
| `feedback_invalid_label` | {"request_id": "ab9b1cedfc55410a950c02e82021bcc0", "action": "override", "proposed": {"service": "unknown"}, "actor": "sre_demo", "actor_role": "on_call_engineer"} | HTTP 422, invalid_proposed | HTTP 422, invalid_proposed | совпало | Обратная связь: правка и эскалация уходят в очередь, остальное пишется как решение инженера |
| `feedback_bad_incident_id` | {"request_id": "ab9b1cedfc55410a950c02e82021bcc0", "action": "escalate", "actor": "sre_demo", "actor_role": "on_call_engineer", "incident_id": "42"} | HTTP 422, incident_id_invalid | HTTP 422, incident_id_invalid | совпало | Обратная связь: правка и эскалация уходят в очередь, остальное пишется как решение инженера |
| `review_queue_pending` | GET /review/queue | HTTP 200, status="ok", state="pending_review" | HTTP 200, status ok | совпало | Очередь показывает элемент, созданный правкой инженера |
| `review_wrong_role` | {"action": "approve", "actor": "sre_demo", "actor_role": "on_call_engineer"} | HTTP 403, review_role_forbidden | HTTP 403, review_role_forbidden | совпало | Правку утверждает ответственный, а не автор предложения |
| `review_self_approval` | {"action": "approve", "actor": "sre_demo", "actor_role": "incident_manager"} | HTTP 403, review_self_approval | HTTP 403, review_self_approval | совпало | Даже с ролью ответственного автор не утверждает свою правку |
| `review_reason_too_short` | {"action": "approve", "actor": "manager_demo", "reason": "ок"} | HTTP 422, review_reason_required | HTTP 422, review_reason_required | совпало | Решение без объяснимой причины не принимается |
| `review_approve` | {"action": "approve", "actor": "manager_demo", "actor_role": "incident_manager"} | HTTP 200, status="ok", applied_to_dataset=false, model_updated=false | HTTP 200, status ok | совпало | Ответственный утверждает правку; данные и модель не меняются |
| `review_idempotent` | {"action": "approve", "actor": "manager_demo"} | HTTP 200, status="ok", idempotent=true | HTTP 200, status ok | совпало | Повтор того же решения не создаёт второе событие |
| `review_transition_forbidden` | {"action": "reject", "actor": "manager_demo2"} | HTTP 409, review_transition_forbidden | HTTP 409, review_transition_forbidden | совпало | Закрытый элемент не переоткрывается: история решений не переписывается |
| `review_unknown_item` | GET /review/rv_000000000000 | HTTP 404, review_not_found | HTTP 404, review_not_found | совпало | Неизвестный элемент очереди — явная ошибка, а не пустой ответ |

Fallback проверяется на отдельном экземпляре сервиса без файла меток: рабочий
артефакт при этом не трогается. Обратная связь идёт после обычного запроса: сервер
помнит `request_id` последних ответов в памяти процесса.

У случаев с сырым телом (`invalid_json`, `wrong_content_type`, `body_too_large`)
в колонке «Вход» указан размер и Content-Type, а не сами байты: 70 000 одинаковых
символов ничего не объясняют. Ответ сервера в машиночитаемом файле приведён целиком.

Эти случаи проверяют контракт, а не качество модели: метки в них не сверяются с
истиной, потому что истины у произвольного текста нет. Качество alpha измерено в
ЛР 10 на validation и остаётся верхней границей (см. `docs/lab10/README.md`).
