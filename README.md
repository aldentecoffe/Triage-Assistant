# SRE Triage Assistant

ML-сервис автоматического триажа инцидентов для SRE-команды телеком-оператора.

> Учебный проект. Сервис помогает дежурному инженеру быстрее понять, что произошло,
> насколько это критично и кто должен заниматься инцидентом.

## Статус

Лабораторные 1–2 — проектирование и организация работы: [проектный план](docs/project-plan.md),
[команда и роли](docs/team-and-roles.md). Лабораторная 3 — ноутбук по CRISP-DM на данных
Wine Quality. Лабораторная 4 — данные проекта: реестр источников, схема, Data Card v1, стратегия
разделения и генератор на 6 000 записей. Лабораторная 5 — разведочный анализ и проверки
качества: 19 проверок, восемь графиков, Data Card 1.1. Лабораторная 6 — разметка и
подготовка данных: инструкция разметчика, пилот на 150 карточках и 30 повторных,
расчёт согласия (каппа 1,00 между проходами; совпадение с набором 0,925 по критичности
и 0,953 по сервису и причине), подготовка признаков без утечки из test, Data Card 1.2.
Лабораторная 7 — baseline: поиск top-3 по TF-IDF и косинусу (NDCG@3 0,629, Recall@3 0,732)
и частотный классификатор по трём выходам. Лабораторная 8 — метрики и анализ ошибок:
шкала релевантности v2.0 (NDCG@3 0,413 по другой шкале, чем 0,629 в работе 7 — числа не сравнимы,
см. [спецификацию](docs/lab8/metric_spec.md)), разрезы по сегментам, таксономия ошибок и гипотеза
для следующей работы. Лабораторная 9 — контролируемый эксперимент: переранжирование пула top-10
по вероятности причины дало +0,067 к NDCG@3 вместо заданных 0,10 и обнулило попадание причины
в top-3 у P1, поэтому изменение не включено; отчёт — [docs/lab9](docs/lab9/README.md).
Лабораторная 10 — архитектурное решение: матрица из пяти вариантов получения меток,
схема компонентов, ADR-01 с допущениями. Критичность ставит правило по таблице
последствий, услугу — голосование по трём ближайшим карточкам, корневую причину —
линейный классификатор; отчёт — [docs/lab10](docs/lab10/README.md).
Лабораторная 11 — запускаемый модуль alpha: сохранённый артефакт (словарь, индекс,
два классификатора), `POST /predict` на FastAPI, журнал обратной связи и набор из
19 сложных случаев; [контракт](docs/lab11/contract.md) и
[инструкция запуска](docs/lab11/README.md).

## Учебные ноутбуки

- Лабораторная 3, сквозной проход по CRISP-DM на данных Wine Quality:
  [notebooks/lab3_wine_quality.ipynb](notebooks/lab3_wine_quality.ipynb). Задача — предсказать
  попадание вина в категорию `quality >= 7` и оценить балл комиссии. В ноутбуке все шесть фаз
  CRISP-DM, метрики на отложенной выборке, разбор ошибок и сохранение пайплайна.
- Лабораторная 5, разведочный анализ инцидентов:
  [notebooks/lab5_incident_eda.ipynb](notebooks/lab5_incident_eda.ipynb). Восемь вопросов,
  19 проверок качества, восемь визуализаций с интерпретацией, просмотр проблемных карточек,
  проверка proxy-признаков и утечек, обновление Data Card. Логика — в
  [src/eda_incidents.py](src/eda_incidents.py), таблица проверок — в
  [docs/lab5/quality_review.md](docs/lab5/quality_review.md).
- Лабораторная 6, разметка и подготовка данных:
  [notebooks/lab6_annotation.ipynb](notebooks/lab6_annotation.ipynb). Пять пунктов задания
  в одном месте: инструкция разметчика, версия набора 1.1, статистика пилота, проверка
  согласия с журналом расхождений и подготовка признаков без утечки из test. Логика —
  в `src/agreement.py` и `src/prepare_features.py`.

## Проблема

В крупном телеком-операторе дежурная смена получает поток инцидентов из разных систем
мониторинга и ITSM. Первичный триаж — определение критичности, затронутого сервиса и
вероятной причины — часто выполняется вручную, занимает время и зависит от опыта инженера.
Ошибки маршрутизации увеличивают MTTR.

## Что делает сервис

По текстовому описанию инцидента (заголовок и описание, опционально источник мониторинга
и регион) сервис возвращает:

- **критичность** — P1–P4 с оценкой уверенности;
- **затронутый сервис/домен** — например, биллинг, BSS/OSS, HLR/HSS, транспорт,
  платформа Kubernetes;
- **вероятную категорию корневой причины** — изменение/деплой, инфраструктура, сеть,
  ёмкость, внешняя система, ошибка конфигурации и т. п.;
- **топ-3 похожих инцидентов** из истории — как подсказку по runbook (план).

Сервис не принимает решение за инженера: он даёт структурированную подсказку и снижает
время первичного разбора.

## Пример запроса и ответа (план)

```http
POST /predict
Content-Type: application/json

{
  "title": "Массовые ошибки авторизации в VoLTE",
  "description": "С 12:05 растёт доля отказов IMS REGISTER, затронуты абоненты Москвы...",
  "monitoring_source": "Prometheus",
  "region": "Москва"
}
```

```json
{
  "severity": {"label": "P1", "confidence": 0.91},
  "service": {"label": "IMS/VoLTE", "confidence": 0.84, "top3": []},
  "root_cause": {"label": "network", "confidence": 0.72},
  "similar_incidents": []
}
```

## Архитектура (план)

```text
Клиент / UI
    │  текст инцидента
    ▼
FastAPI  ──►  предобработка текста  ──►  модели
    │                                      │
    │                                      ├─ severity
    │                                      ├─ service
    │                                      └─ root cause
    ▼
JSON-ответ + топ похожих инцидентов
```

## Стек

- Python 3.11+ (эталонное окружение — 3.12.10), pandas, NumPy
- scikit-learn, TF-IDF, линейные модели и ансамбли
- NLTK / spaCy для обработки русского текста
- FastAPI, uvicorn, Pydantic, Jinja2
- Docker, pytest, Git/GitHub
- Jupyter Notebook / Google Colab для экспериментов

## Данные

- Основной источник — синтетический генератор инцидентов по доменной модели
  телеком-инфраструктуры (6–10 тыс. записей). Версия 1.1 — 6 000 записей после очистки,
  28 сценариев отказов, 7 сервисов, 6 категорий причин. Критичность выводится из
  формулировки последствия по правилу инструкции разметчика, а не разыгрывается.
- Публичный корпус IT-заявок — для проверки переноса и предобучения представлений.
  [IT Service Ticket Classification Dataset](https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset).
  Лицензия не подтверждена, в расчётах не используется.
- Реальные данные оператора, персональные данные и коммерческая тайна не используются.
  Анонимизированная выгрузка — только при наличии разрешения.

Реестр источников, схема и Data Card: [docs/lab4](docs/lab4/). Пайплайн:

```bash
python src/generate_incidents.py --count 6000
python src/prepare_dataset.py
python src/split_dataset.py
python src/eda_incidents.py
python src/prepare_features.py
python src/triage_baseline.py run
python src/alpha_api.py build
python -m pytest tests -q
```

`eda_incidents.py` печатает таблицу из 19 проверок, пишет `docs/lab5/quality_checks.csv`
и восемь графиков в `docs/lab5/figures`; файлы данных он не меняет.
`prepare_features.py` считает словарь и IDF только по train и пишет
`docs/lab6/features_manifest.json`, по которому видно состав признаков.
`triage_baseline.py run` оценивает два baseline ЛР 7 и пишет отчёты в `docs/lab7`. Поиск
по произвольному тексту: `python src/triage_baseline.py search --query "рост таймаутов Diameter"`.
`experiment.py run` проверяет гипотезу ЛР 9 на validation, `freeze` фиксирует решение по заранее
заданным условиям, `test` считает контроль на test и без `freeze` не запускается.
`alpha_api.py build` собирает артефакт alpha, `predict`, `serve`, `check` и `examples`
запускают модуль, сервер и набор случаев ЛР 11. `hitl_check.py all` делает замер
удержаний, прогоняет два случая правки и эскалации и рисует схему потока ЛР 12;
`knowledge_probe.py` воспроизводит измеренную и отклонённую альтернативу со
сигнальным лексиконом.

Подробнее: [data/README.md](data/README.md).

## Целевые метрики

| Задача | Метрика | Цель |
|---|---|---|
| Критичность | F1-macro / recall P1 | ≥ 0,75 / ≥ 0,90 |
| Сервис | F1-macro / top-3 accuracy | ≥ 0,80 / ≥ 0,90 |
| Корневая причина | F1-macro | ≥ 0,65 |
| Сервис | время ответа | < 1 с на инцидент |

Текущие значения и порог приёмки по поиску похожих инцидентов — в
[спецификации метрик работы 8](docs/lab8/metric_spec.md); цели выше остаются целями плана
и на отложенной выборке пока не достигнуты.

## Структура репозитория

```text
.
├── README.md
├── requirements.txt
├── config/            # параметры alpha без секретов
├── data/              # политика и схема данных; сырые данные не коммитятся
├── docs/              # проектный план и документация
├── notebooks/         # EDA и эксперименты
├── src/               # код пайплайна и сервиса
├── models/            # артефакты моделей (не коммитятся)
└── tests/             # pytest
```

## Быстрый старт

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/generate_incidents.py --count 6000
python src/prepare_dataset.py
python src/split_dataset.py
python src/prepare_features.py
python src/triage_baseline.py run
python src/eval_report.py run
python src/experiment.py run
python src/alpha_api.py build
python src/hitl_check.py all
python src/alpha_api.py serve
```

Модуль alpha отвечает на `POST /predict` и `POST /feedback`, очередь
рассмотрения — на `GET /review/queue` и `POST /review/{item_id}`; запрос без
сервера: `python src/alpha_api.py predict --query "..."`. Установка,
конфигурация, отказы и ограничения — в [docs/lab11/README.md](docs/lab11/README.md),
слой знаний и очередь — в [docs/lab12/README.md](docs/lab12/README.md).

Полные условия, метрики и оговорки — в документации работ 7–11 ниже.

## Документация

- [Проектный план](docs/project-plan.md)
- [Команда и роли](docs/team-and-roles.md)
- [Политика данных](data/README.md)
- Лабораторная 4: [реестр источников](docs/lab4/sources.md), [схема данных](docs/lab4/schema.md),
  [Data Card](docs/lab4/data_card.md), [стратегия разделения, разметка и план B](docs/lab4/split_and_plan.md)
- Лабораторная 5: [как запустить анализ](docs/lab5/eda_run.md),
  [проверки качества и примеры](docs/lab5/quality_review.md),
  [обновление Data Card до 1.1](docs/lab5/data_card_update.md)
- Лабораторная 6: [инструкция разметчика](docs/lab6/annotation_guideline.md),
  [план пилота](docs/lab6/pilot_plan.md),
  [результаты разметки](docs/lab6/annotation_results.md),
  [обновление Data Card до 1.2](docs/lab6/data_card_update.md)
- Лабораторная 7: [как запустить baseline и что он показал](docs/lab7/README.md),
  [условия прогона](docs/lab7/settings.md), [таблицы метрик](docs/lab7/metrics.md),
  [подборка удачных и проблемных ответов](docs/lab7/cases.md)
- Лабораторная 8: [метрики и анализ ошибок](docs/lab8/README.md),
  [спецификация метрик](docs/lab8/metric_spec.md), [разрезы baseline](docs/lab8/segments.md),
  [таксономия ошибок](docs/lab8/error_taxonomy.md), [ручной расчёт](docs/lab8/manual_calculation.md),
  [связь с ценностью](docs/lab8/value_link.md), [гипотеза для работы 9](docs/lab8/hypothesis.md)
- Лабораторная 9: [как устроен эксперимент и что он показал](docs/lab9/README.md),
  [карточка гипотезы и конфигурация](docs/lab9/experiment_plan.md),
  [журнал запуска](docs/lab9/experiment_log.md),
  [сравнительная таблица](docs/lab9/comparison.md),
  [интерпретация и решение](docs/lab9/decision.md)
- Лабораторная 10: [как выбрать источник меток и что показала матрица](docs/lab10/README.md),
  [матрица выбора](docs/lab10/architecture_matrix.md),
  [схема компонентов и отказов](docs/lab10/architecture.md),
  [ADR-01, инструменты и допущения](docs/lab10/architecture_decision.md)
- Лабораторная 11: [контракт alpha 1.0](docs/lab11/contract.md),
  [установка, запуск и ограничения](docs/lab11/README.md),
  [сложные случаи](docs/lab11/results/cases.md),
  [примеры запросов и ответов](docs/lab11/results/examples.md)
- Лабораторная 12: [слой знаний и очередь рассмотрения](docs/lab12/README.md),
  [описание слоя знаний](docs/lab12/knowledge_layer.md),
  [поток решений](docs/lab12/decision_flow.md),
  [протокол обратной связи](docs/lab12/feedback_protocol.md),
  [исправление и отказ](docs/lab12/correction_and_escalation.md),
  [дополнение к контракту](docs/lab12/contract_addendum.md),
  [замер удержаний](docs/lab12/results/measurement.md),
  [отклонённый лексикон](docs/lab12/results/lexicon_probe.md)
- Диагностика: [устойчивость результата по 14 сценариям](docs/diagnostics/scenario_cv.md) —
  leave-one-scenario-out на train и цена того, что validation оказался оптимистичной выборкой

## Ограничения

- Синтетические данные ограничены шаблонами; качество на реальных инцидентах требует
  отдельной валидации.
- Сервис — помощник, а не замена дежурному инженеру и промышленным ITSM/AIOps-платформам.
- Проект учебный; он не содержит конфигураций и данных оператора.
