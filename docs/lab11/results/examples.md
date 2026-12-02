# Примеры запуска alpha 1.0

Два ответа ниже — фактический вывод сервиса, а не переписанный вручную JSON.
Полный набор запросов и ответов, включая ошибочные, лежит в
`results/api_examples.json`; там же версии модели и отпечаток конфигурации.
Ответы ниже приведены целиком. У запроса `too_long` тело не печатается: это
900 слов и 4 500 символов, и оно не влияет на ответ; для случаев с сырым телом
машиночитаемый файл хранит размер, SHA-256 и Content-Type. Между прогонами
меняются `latency_ms`, `request_id` и `received_at` в ответах обратной связи.

## Обычный запрос

```json
{
  "title": "Не открывается карточка клиента в BSS",
  "description": "После обновления интеграции BSS с CRM карточка клиента не открывается, операторы не могут оформить заказ на подключение тарифа, API заказов отвечает ошибкой.",
  "monitoring_source": "Prometheus",
  "region": "Краснодар"
}
```

HTTP 200, статус `ok`:

```json
{
  "request_id": "c87a4bbd60944860b35478609e9302f6",
  "input": {
    "char_len": 195,
    "token_count": 28,
    "title_used": true,
    "monitoring_source": "Prometheus",
    "region": "Краснодар"
  },
  "catalogue_policy": "demo_allowed_only",
  "model_versions": {
    "alpha": "1.0",
    "vectorizer": "1.0",
    "cause_classifier": "1.0",
    "severity_classifier": "1.0",
    "impact_table": "1.1",
    "dataset": "1.1",
    "prompt_template": null,
    "config": "1.0"
  },
  "human_decision_required": true,
  "disclaimer": "score — косинусное сходство TF-IDF, а не вероятность правильной метки и не подтверждение прав на текст; метка носит рекомендательный характер, решение принимает инженер",
  "status": "ok",
  "severity": {
    "label": "P2",
    "basis": "impact_phrase",
    "confidence": null,
    "requires_review": false
  },
  "service": {
    "label": "bss",
    "support": 1.0,
    "requires_review": false
  },
  "root_cause": {
    "label": "capacity",
    "confidence": 0.834337,
    "requires_review": true
  },
  "similar_incidents": [
    {
      "incident_id": "I005556",
      "score": 0.212758,
      "service": "bss",
      "root_cause": "capacity",
      "severity": "P3",
      "created_at": "2026-08-14T08:30",
      "excerpt": "API заказов не держит нагрузку; thread_pool_busy_pct 100 %. Часть заявок пришлось оформить вручную. CI-339913, узел host-krd014."
    },
    {
      "incident_id": "I005665",
      "score": 0.212758,
      "service": "bss",
      "root_cause": "capacity",
      "severity": "P3",
      "created_at": "2026-10-19T23:07",
      "excerpt": "API заказов не держит нагрузку; thread_pool_busy_pct 100 %. Часть заявок пришлось оформить вручную. CI-333428, узел host-khv084."
    },
    {
      "incident_id": "I001370",
      "score": 0.206088,
      "service": "bss",
      "root_cause": "capacity",
      "severity": "P3",
      "created_at": "2026-10-06T14:50",
      "excerpt": "API заказов не держит нагрузку; order_api_p95_ms 8 770 мс. Часть заявок пришлось оформить вручную. CI-338424, узел host-kzn164."
    }
  ],
  "review_reasons": [
    "root_cause_always_review"
  ],
  "degraded": [],
  "latency_ms": 18.774
}
```

## Отказ: текст длиннее лимита

Запрос: 900 слов и 4 500 символов вместо допустимых 4 000 (тело в отчёте не печатается).

```json
{
  "status": "error",
  "error": "too_long",
  "message": "запрос длиннее 4000 символов; текст не обрезается",
  "request_id": "dbafdf672b644242ba643944dc0f265b"
}
```

Отсутствие совпадений — не ошибка: на неизвестном языке сервис отвечает
`200` и `status: no_matches`, а ошибка входа отвечает `4xx` и кодом в поле
`error`. Случаи `unknown_language` и `empty` в `cases.md` показывают разницу.
