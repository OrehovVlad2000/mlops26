# mlops26

Курсовой проект ML/DLOps · Inside Airbnb.

Текущий этап:
- чтение данных из S3 с переходом на локальную копию при сбое доступа или сети (`01_read_data.ipynb`);
- обучение модели (`02_training.ipynb`) и sklearn Pipeline (`03_pipeline.ipynb`);
- обучение в Docker (`train.py`, `train.Dockerfile`) и API для предсказаний (`api.py`, `api.Dockerfile`) через `compose.yaml`;
- трекинг экспериментов в MLflow (`04_mlflow.ipynb`);
- автотесты на `pytest` (`tests/`).
- CI на GitHub Actions (`.github/workflows/tests.yml`).
- локальное Streamlit-приложение для анализа предсказаний (`app.py`, `sample_predictions/`).

## Данные

Источник: Inside Airbnb.

CSV-файл хранится в S3.

Размер: 5724 строки, 13 столбцов.

Столбцы: `listing_id`, `snapshot_date`, `latitude`, `longitude`, `accommodates`,
`bathrooms`, `bedrooms`, `beds`, `minimum_nights`, `neighbourhood_cleansed`,
`property_type`, `room_type`, `price`.

Данные не хранятся в Git. Копия того же CSV лежит локально в `data/train.csv`.

## Структура проекта

```
mlops26/
├── .github/
│   └── workflows/
│       └── tests.yml
├── app.py
├── sample_predictions/
│   ├── baseline_predictions.csv
│   └── new_predictions.csv
├── data/
├── models/
├── 01_read_data.ipynb
├── 02_training.ipynb
├── 03_pipeline.ipynb
├── 04_mlflow.ipynb
├── train.py
├── train.Dockerfile
├── api.py
├── api.Dockerfile
├── compose.yaml
├── requirements.txt
├── .dockerignore
├── .gitignore
├── README.md
├── pytest.ini
└── tests/
    ├── conftest.py
    ├── test_data.py
    ├── test_pipeline.py
    └── test_api.py
```

## Обучение модели

Ноутбук `02_training.ipynb`. Данные читаются напрямую из S3 через boto3.

- Задача: регрессия, целевая переменная `price`.
- Удаляются столбцы `listing_id` и `snapshot_date` (одна дата на все строки).
- Удаляются объявления с ценой выше 99-го процентиля.
- Разделение train/test: 80/20, `random_state=42`.
- Пропуски в числовых признаках заполняются медианой по train.
- Модель: `CatBoostRegressor`, обучается на `log1p(price)`.

Метрики на тестовой выборке:

| Модель | MAE | RMSE | R2 |
| --- | --- | --- | --- |
| Baseline (медиана) | 109.474 | 171.180 | -0.083 |
| CatBoost (log price) | 62.086 | 103.393 | 0.605 |

## Pipeline

Ноутбук `03_pipeline.ipynb` объединяет предобработку признаков и модель в один `sklearn.pipeline.Pipeline`.

- Данные, удаление выбросов по цене (выше 99-го процентиля) и разделение на train/test (80/20, `random_state=42`) такие же, как в `02_training.ipynb`.
- `ColumnTransformer` нужен, потому что признаки разных типов обрабатываются по-разному: в числовых пропуски заполняются медианой (`SimpleImputer`), категориальные передаются без изменений, так как CatBoost кодирует их сам.
- `TransformedTargetRegressor` обучает `CatBoostRegressor` на `log1p(price)` и возвращает предсказания в исходной шкале через `expm1`.
- Все преобразования обучаются только на train.
- Обученный Pipeline сохраняется через `pickle` в `models/model.pkl`. Файл создаётся при запуске ноутбука и не хранится в репозитории (`models/` в `.gitignore`).
- Pipeline загружается из `models/model.pkl` и делает предсказания без повторного обучения; они совпадают с предсказаниями до сохранения.

| Модель | MAE | RMSE | R2 |
|---|---|---|---|
| Pipeline (CatBoost, log price) | 62.086 | 103.393 | 0.605 |

## Обучение в Docker

Скрипт `train.py` повторяет `03_pipeline.ipynb`: читает данные из S3, удаляет выбросы, обучает Pipeline, выводит метрики MAE, RMSE и R2 и сохраняет Pipeline в `model.pkl`.

- `train.Dockerfile`: образ на основе `python:3.12-slim`, зависимости ставятся из `requirements.txt`, при запуске выполняется `python train.py`.
- `compose.yaml`: сервис `train`, модель сохраняется в Docker volume `model_data` (путь в контейнере `/app/models/model.pkl`).
- `.dockerignore`: `.env`, `.venv`, `data/`, `models/` и другие лишние файлы не попадают в сборку.

Переменные окружения сервиса `train`:

| Переменная | Откуда берётся |
| --- | --- |
| `access_key`, `secret_key` | файл `.env` (через `env_file`), в образ и `compose.yaml` не попадают |
| `S3_BUCKET`, `S3_KEY`, `S3_ENDPOINT`, `S3_REGION` | `compose.yaml` |
| `MODEL_PATH` | `compose.yaml` |

Метрики на тестовой выборке совпадают с `03_pipeline.ipynb`: MAE 62.086, RMSE 103.393, R2 0.605.

## API

Приложение FastAPI в `api.py`. При старте загружает обученный Pipeline из `model.pkl` (без обучения), путь задаётся переменной `MODEL_PATH`.

- `POST /predict` принимает JSON с признаками объявления и возвращает предсказанную цену: `{"price": ...}`.
- Поля запроса: `latitude`, `longitude`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights`, `neighbourhood_cleansed`, `property_type`, `room_type`. Поля `bathrooms`, `bedrooms`, `beds`, `minimum_nights` необязательные: пропуски заполняет Pipeline.
- `api.Dockerfile`: образ на основе `python:3.12-slim`, зависимости из `requirements.txt`, запуск через `uvicorn` на порту 8000.
- В `compose.yaml` сервис `api` подключает тот же volume `model_data` (только чтение), пробрасывает порт `8000:8000` и запускается после успешного завершения `train` (`depends_on` с `condition: service_completed_successfully`).

Пример запроса:

```json
{"latitude":51.43411,"longitude":-0.16102,"accommodates":2,"bathrooms":1.0,"bedrooms":1.0,"beds":1.0,"minimum_nights":1.0,"neighbourhood_cleansed":"Wandsworth","property_type":"Entire serviced apartment","room_type":"Entire home/apt"}
```

Ответ:

```json
{"price": 155.6}
```

## MLflow

Ноутбук `04_mlflow.ipynb` подключает `mlflow` как Python-библиотеку к обучению Pipeline, переиспользуя `read_s3_csv`, `prepare_data` и `build_pipeline` из `train.py`.

- Эксперимент `mlops26-airbnb` записывается локально (`mlflow.db` и `mlruns/`, оба в `.gitignore`).
- Для каждого запуска логируются гиперпараметры (`iterations`, `learning_rate`, `depth`), метрики на тестовой выборке (`MAE`, `RMSE`, `R2`) и обученный Pipeline как артефакт (`mlflow.sklearn.log_model`, формат `pickle`).
- Сравнение запусков выводится в ноутбуке через `mlflow.search_runs()`, отсортировано по `MAE`:

| Запуск | iterations | learning_rate | depth | MAE | RMSE | R2 |
|---|---|---|---|---|---|---|
| `catboost_depth8` | 1000 | 0.05 | 8 | 61.776 | 102.365 | 0.613 |
| `catboost_iter1500_lr003` | 1500 | 0.03 | 6 | 62.052 | 102.944 | 0.608 |
| `catboost_base` | 1000 | 0.05 | 6 | 62.086 | 103.393 | 0.605 |

## Тестирование

Автотесты на `pytest` лежат в папке `tests/` и запускаются локально без реального доступа к S3, полного обучения и работающего Docker API.

- `tests/conftest.py` — общий небольшой набор данных (20 строк + выброс) и быстро обученный Pipeline (10 итераций).
- `tests/test_data.py` — тест чтения CSV через `read_s3_csv` с mock-клиентом S3 и тест `prepare_data` (удаление выброса и разделение признаков).
- `tests/test_pipeline.py` — тест заполнения пропусков медианой в `ColumnTransformer`, проверки количества и значений предсказаний, а также сохранения и загрузки Pipeline через `pickle` с совпадением предсказаний.
- `tests/test_api.py` — тест `POST /predict` через `fastapi.testclient.TestClient` (валидный запрос возвращает `200` и `price`, некорректный — `422`).

Запуск из корня проекта:

```bash
pytest
```

## CI (GitHub Actions)

Workflow `.github/workflows/tests.yml` запускается автоматически при каждом `push` и `pull_request`.

- Использует runner `ubuntu-latest` и Python `3.12`.
- Устанавливает зависимости из `requirements.txt` и запускает `pytest -v`.
- Работает без Docker, S3-секретов, MLflow-сервера и полного обучения модели.

## Streamlit

Файл `app.py` — локальное Streamlit-приложение для анализа результатов инференса без обращения к S3, Docker и API.

- Поддерживает загрузку CSV-файлов для базовой и новой выборок через боковую панель (по умолчанию открываются примеры из `sample_predictions/`).
- Показывает число объектов, ключевые метрики с дельтой (`Среднее`, `Медиана`, `95-й перцентиль`) и сводную таблицу статистик для базовой и новой выборок.
- Строит визуализации для сравнения распределений: наложенную гистограмму с медианами, boxplot и среднюю предсказанную цену по `room_type`.

Запуск из корня проекта:

```bash
streamlit run app.py
```

## Окружение

Python 3.12. Команды выполняются в терминале из папки репозитория.

### Вариант 1: venv (PyCharm, Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Вариант 2: conda

```bash
conda create -n mlops26 python=3.12 -y
conda activate mlops26
conda install jupyterlab ipykernel pandas boto3 python-dotenv scikit-learn catboost -y
python -m ipykernel install --user --name mlops26 --display-name "mlops26"
```

## Настройка S3

Ключи доступа не хранятся в репозитории. Они читаются из переменных окружения
через файл `.env` в корне проекта:

```
access_key=<ACCESS_KEY_ID>
secret_key=<SECRET_ACCESS_KEY>
```

| Переменная | Описание |
| --- | --- |
| `access_key` | идентификатор ключа доступа к S3 |
| `secret_key` | секретный ключ доступа к S3 |

Параметры подключения в ноутбуке:

- endpoint: `https://storage.yandexcloud.net`
- region: `ru-central1`

## Запуск

### PyCharm

1. Откройте папку проекта в PyCharm.
2. Выберите интерпретатор из `.venv`.
3. Откройте `01_read_data.ipynb` и выполните ячейки сверху вниз.

### Jupyter Lab (conda)

```bash
conda activate mlops26
jupyter lab
```

В Jupyter откройте `01_read_data.ipynb`, выберите ядро **mlops26**
и выполните ячейки сверху вниз.

При ошибке доступа к S3 ноутбук выводит тип ошибки и читает локальную копию
`data/train.csv`.

### Docker

Нужен запущенный Docker и файл `.env` с ключами в корне проекта.

```bash
docker compose up --build
```

Сначала выполняется сервис `train`: он обучает модель, сохраняет `model.pkl` в volume и завершается с кодом 0. После этого запускается `api`. Запрос можно отправить через страницу `http://127.0.0.1:8000/docs`: `POST /predict` → Try it out → Execute.

Остановка:

```bash
docker compose down
```

Проверить модель в volume:

```bash
docker run --rm -v mlops26_model_data:/models python:3.12-slim ls -l /models
```