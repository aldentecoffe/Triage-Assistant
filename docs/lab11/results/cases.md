# Сложные случаи alpha 1.0

Таблица собрана командой `python src/alpha_api.py examples`: ожидание задано в коде
(`src/alpha_api.py`, `CASES`), факт — ответ ASGI-приложения на этот запрос. Полный
машиночитаемый прогон с телами ответов лежит в `results/cases_results.json`,
примеры запросов и ответов — в `results/api_examples.json`.

Итог прогона: 19 из 19 случаев совпали.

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
| `feedback_override` | {"request_id": "8fcd379ea69a447984ddc5af2b1f5a02", "action": "override", "proposed": {"severity": "P3"}, "note": "проверено вручную"} | HTTP 200 | HTTP 200, status recorded | совпало | Журнал обратной связи: дописывание без текста запроса |
| `feedback_unknown_id` | {"request_id": "00000000000000000000000000000000", "action": "accept"} | HTTP 404, unknown_request_id | HTTP 404, unknown_request_id | совпало | Журнал обратной связи: дописывание без текста запроса |
| `feedback_invalid_action` | {"request_id": "8fcd379ea69a447984ddc5af2b1f5a02", "action": "approve"} | HTTP 422, invalid_action | HTTP 422, invalid_action | совпало | Журнал обратной связи: дописывание без текста запроса |
| `feedback_invalid_label` | {"request_id": "8fcd379ea69a447984ddc5af2b1f5a02", "action": "override", "proposed": {"service": "unknown"}} | HTTP 422, invalid_proposed | HTTP 422, invalid_proposed | совпало | Журнал обратной связи: дописывание без текста запроса |

Fallback проверяется на отдельном экземпляре сервиса без файла меток: рабочий
артефакт при этом не трогается. Обратная связь идёт после обычного запроса: сервер
помнит `request_id` последних ответов в памяти процесса.

У случаев с сырым телом (`invalid_json`, `wrong_content_type`, `body_too_large`)
в колонке «Вход» указан размер и Content-Type, а не сами байты: 70 000 одинаковых
символов ничего не объясняют. Ответ сервера в машиночитаемом файле приведён целиком.

Эти случаи проверяют контракт, а не качество модели: метки в них не сверяются с
истиной, потому что истины у произвольного текста нет. Качество alpha измерено в
ЛР 10 на validation и остаётся верхней границей (см. `docs/lab10/README.md`).
