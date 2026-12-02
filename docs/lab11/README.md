# alpha 1.0: локальный модуль триажа

> **Обновление ЛР 12.** Контракт расширен до версии 1.1: добавлены слой знаний,
> маршрутизация, удержание ответа и очередь рассмотрения `/review/*`. Изменилось
> одно значение: `override` теперь даёт `pending_review`, а не `recorded`, потому
> что правку утверждает ответственный. Отчёты в `results/` пересобраны командой
> `python src/alpha_api.py examples` на действующем коде (31 случай). Что именно
> изменилось — [docs/lab12/contract_addendum.md](../lab12/contract_addendum.md).

Модуль принимает текст инцидента и возвращает критичность, услугу, корневую
причину и top-3 похожих карточек. Критичность ставит правило по таблице
последствий, услугу — голосование по трём соседям, причину — логистическая
регрессия. Это поисковый трек: генеративной модели, шаблона запроса и внешнего
контекста здесь нет.

Контракт: [contract.md](contract.md). Схема компонентов и решение о метках:
[docs/lab10/architecture.md](../lab10/architecture.md).

## Требования

- Python 3.11 или новее; инструкция проверена на 3.12.10.
- Рабочая папка — корень репозитория `project/`, все команды ниже выполняются из неё.
- Пакеты из `requirements.txt`: pandas, scikit-learn, joblib, FastAPI, uvicorn,
  Pydantic, pytest, httpx. NLTK и spaCy перечислены в файле, но модуль их не
  импортирует.
- Сеть и API-ключи не нужны: модель обучается на локальном наборе, запросы
  уходят только на localhost.

## Установка

Windows PowerShell:

```powershell
cd project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux и macOS:

```bash
cd project
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Данные и артефакт

Набор строится из seed и не хранится в репозитории. Полный пайплайн:

```powershell
python src/generate_incidents.py --count 6000
python src/prepare_dataset.py
python src/split_dataset.py
python src/prepare_features.py
python src/alpha_api.py build
```

`build` читает только train, проверяет SHA-256 словаря по манифесту ЛР 6 и
пишет два файла: `models/alpha/alpha_index.joblib` (словарь, матрица, карточки)
и `models/alpha/alpha_labels.joblib` (два классификатора). Каталог `models/`
исключён из git, поэтому после клонирования артефакт нужно собрать заново.

Ожидаемый вывод:

```text
карточек: 3600
словарь: 3799 признаков, манифест совпал: True
индекс: models\alpha\alpha_index.joblib (2910446 байт)
метки: models\alpha\alpha_labels.joblib (306054 байт)
конфигурация: 1.0, sha256 34b4a7a548a6…
отчёт: docs/lab11/results/build_report.json
```

Отчёт сборки с версиями, хешами файлов и границами лимитов лежит в
`docs/lab11/results/build_report.json`.

## Один запрос без сервера

```powershell
python src/alpha_api.py predict --query "После обновления интеграции BSS с CRM карточка клиента не открывается, операторы не могут оформить заказ на подключение тарифа, API заказов отвечает ошибкой."
```

Ответ — JSON в stdout: `status: ok`, `severity.label: P2` с
`basis: impact_phrase`, `service.label: bss`, три карточки в
`similar_incidents`. Полный фактический ответ и ответ на ошибку:
[docs/lab11/results/examples.md](results/examples.md).

Если нужен запрос с `title`, `monitoring_source` и `region`, сохраните объект в
файл и передайте его командой `predict --file request.json` (если в файле
список, берётся первый объект). Вариант `predict --json` тоже есть, но в
PowerShell кавычки внутри JSON приходится экранировать, поэтому для примеров он
не используется.

Коды выхода: `0` — ответ 200, `2` — ошибка контракта 4xx, `3` — артефакт
недоступен (5xx). Ошибка печатается в stderr тем же JSON-объектом, что отдал бы
сервер.

## HTTP-сервер

```powershell
python src/alpha_api.py serve
```

Сервер слушает `127.0.0.1:8000`. В другом терминале PowerShell:

```powershell
$body = @{description='После обновления интеграции BSS с CRM карточка клиента не открывается, операторы не могут оформить заказ на подключение тарифа.'} | ConvertTo-Json
$bytes = [Text.Encoding]::UTF8.GetBytes($body)
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/predict' -Method Post -ContentType 'application/json; charset=utf-8' -Body $bytes
```

Проверка состояния:

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health'
```

OpenAPI-схема: `http://127.0.0.1:8000/docs`. Остановка — Ctrl+C.

## Обратная связь

`POST /feedback` дописывает решение инженера в журнал
`data/feedback/feedback.jsonl`. Текст запроса не сохраняется: в записи лежит
SHA-256 нормализованного текста. Примечание инженера хранится дословно, поэтому
персональные данные в `note` писать нельзя.

```powershell
$decision = @{request_id='<request_id из ответа>'; action='override'; proposed=@{severity='P3'}; note='проверено вручную'} | ConvertTo-Json -Depth 4
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/feedback' -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($decision))
```

Пример записи: `docs/lab11/results/feedback_example.jsonl`. Сервер помнит
последние 1 000 ответов в памяти процесса; после перезапуска старые
`request_id` неизвестны.

## Тесты

```powershell
python -m pytest tests/test_alpha_core.py tests/test_alpha_api.py -q
```

Ожидаемый результат: `249 passed`. Полный набор репозитория — `897 passed`,
около 90 секунд.

Тесты проверяют контракт, а не качество меток: у произвольного текста нет
истины. Качество alpha измерено в ЛР 10 на validation и остаётся верхней
границей, потому что сценарии validation ближе к train, чем средний сценарий
(разбор: [docs/diagnostics/scenario_cv.md](../diagnostics/scenario_cv.md)).

## Сложные случаи и отчёты

```powershell
python src/alpha_api.py check
python src/alpha_api.py examples
```

`check` прогоняет 19 случаев через ASGI-приложение и только печатает «ок» или
расхождение: отчёты и рабочий журнал он не трогает, случаи идут с временным
журналом обратной связи. `examples` делает то же и перезаписывает `cases.md`,
`examples.md`, `cases_results.json` и `api_examples.json` в
`docs/lab11/results/`. Сейчас проходят все 19.

Случаи: обычный запрос, английская фраза последствия, запрос без фразы (работает
классификатор), неизвестный язык, пустая строка, короткий текст, длинный текст,
число вместо строки, массив вместо объекта, лишнее поле, битый JSON, неверный
Content-Type, тело больше лимита, неизвестный путь, fallback без файла меток и
четыре сценария обратной связи.

## Конфигурация

`config/alpha.json`, секретов в нём нет.

| Ключ | Значение | Смысл |
|---|---|---|
| `config_version` | `1.0` | версия набора параметров; входит в ответ и артефакт |
| `paths.train_csv` | `data/processed/incidents_train_v1.1.csv` | единственная выборка для обучения |
| `paths.manifest` | `docs/lab6/features_manifest.json` | отпечаток словаря для сверки |
| `paths.index_artefact` | `models/alpha/alpha_index.joblib` | словарь, матрица, карточки |
| `paths.labels_artefact` | `models/alpha/alpha_labels.joblib` | два классификатора |
| `paths.feedback_log` | `data/feedback/feedback.jsonl` | дописываемый журнал |
| `limits.top_k` | `3` | число соседей в выдаче и в голосовании |
| `limits.max_query_chars` | `4000` | предел объединённого текста |
| `limits.min_query_words` | `5` | минимум слов |
| `limits.max_body_bytes` | `65536` | предел тела запроса |
| `limits.max_excerpt_chars` | `140` | длина фрагмента в карточке |
| `review.service_support_threshold` | `0.5` | доля веса, ниже которой услуга идёт с флагом |
| `feedback.memo_size` | `1000` | сколько ответов помнить для обратной связи |
| `server.host`, `server.port` | `127.0.0.1`, `8000` | адрес локального сервера |
| `secrets` | пояснение без значений | ключей нет; при появлении API ключ хранится вне репозитория |

Изменение любого параметра — новая конфигурация: поднимите `config_version`,
пересоберите артефакт и отчёты. `/health` показывает оба хеша, загруженной
конфигурации и той, с которой собран артефакт; расхождение видно в поле
`config_matches_build`.

## Границы доверия

Модуль слушает localhost и рассчитан на доверенные входы. Артефакты
загружаются через `joblib`, то есть pickle: файлы из `models/` считаются
выходом `build`, а не данными извне. Подменённый pickle выполнится до проверки
хеша, поэтому каталог моделей нельзя принимать от посторонних. Пути в
`config/alpha.json` тоже доверенные: `build` пишет туда, куда указано в
`paths`.

## Проверка инструкции

Команды выше выполнены 2 декабря 2026 года: сборка артефакта, один запрос в
новом процессе, `check` (19 из 19) и тесты. Отдельно проверена установка с нуля
во временном окружении: `python -m venv`, `pip install -r requirements.txt`,
затем тесты модуля — 249 passed.

## Ограничения

- Набор синтетический, 6 000 карточек и 28 сценариев. Перенос на реальные
  инциденты не измерен.
- Метрики ЛР 10: услуга 0,301, причина 0,266 F1-macro. На leave-one-scenario-out
  те же источники дают 0,087 и 0,111, поэтому validation — оптимистичная оценка.
  Цели плана 0,80 и 0,65 не достигнуты.
- Критичность держится на таблице фраз. На синтетике она воспроизводит
  определение метки, на свободном тексте это поиск ключевой фразы, а не оценка
  серьёзности.
- Корневая причина всегда идёт с флагом: F1-macro 0,266, вероятности
  классификатора не откалиброваны, а порог, который бы отделил надёжные
  ответы, в ЛР 10 не нашёлся.
- Обратная связь живёт в памяти процесса; автоматического переобучения нет.
- Аутентификации, ограничения частоты и нескольких воркеров нет. Сервер
  предназначен для localhost, а не для сети.
- Runbook, определение языка и генерация текста в alpha 1.0 не реализованы.

## Файлы

| Файл | Что внутри |
|---|---|
| `src/alpha_core.py` | конфигурация, сборка и загрузка артефакта, прогноз, журнал |
| `src/alpha_api.py` | FastAPI, коды ошибок, набор случаев, отчёты, командная строка |
| `config/alpha.json` | параметры без секретов |
| `docs/lab11/contract.md` | контракт: вход, выход, статусы, ошибки |
| `docs/lab11/results/cases.md` | сложные случаи: ожидание и факт |
| `docs/lab11/results/examples.md` | полные примеры запроса и ответа |
| `docs/lab11/results/build_report.json` | версии, хеши артефакта, лимиты |
| `tests/test_alpha_core.py` | 166 тестов ядра |
| `tests/test_alpha_api.py` | 83 теста HTTP-слоя и отчётов |
