# mlops26

Курсовой проект ML/DLOps · Inside Airbnb.

Текущий этап: чтение данных из S3 с переходом на локальную копию
при сбое доступа или сети (`01_read_data.ipynb`).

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
├── data/
├── models/
├── 01_read_data.ipynb
├── requirements.txt
├── .gitignore
└── README.md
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
conda install jupyterlab ipykernel pandas boto3 python-dotenv -y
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