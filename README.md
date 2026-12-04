# rag-project-sydorenko

RAG-система для пошуку книжки за описом (сценарій «tip of my tongue»). Навчальний проєкт з дисципліни «Технології розробки гібридних систем штучного інтелекту».

## Зміст

- [Сценарій використання](#сценарій-використання)
- [Корпус даних](#корпус-даних)
- [Технологічний стек](#технологічний-стек)
- [Встановлення](#встановлення)
- [Підготовка даних](#підготовка-даних)
- [Векторний індекс](#векторний-індекс)
- [Пошук і оцінювання](#пошук-і-оцінювання)
- [Структура репозиторію](#структура-репозиторію)
- [Етапи проєкту](#етапи-проєкту)

## Сценарій використання

Читач пам'ятає сюжет, героїв чи окремі епізоди книжки, але не може згадати її назву й автора. Він описує книжку своїми словами, а система знаходить у корпусі найближчі описи та повертає назву, автора й уривок, що підтверджує відповідь.

Типовий запит: `A story about a group of boys stranded on an island who try to organise themselves and gradually turn savage`.

Обмеження системи:

- мова запитів, відповідей і корпусу лише англійська;
- один текстовий запит до 600 символів, діалог з уточненнями не передбачено;
- інтерфейс командного рядка, один запит дає одну відповідь;
- відповідь містить до трьох книжок, а для кожної назву, автора й рік (якщо вони є в записі) та уривок опису;
- система використовує лише відібрану підмножину корпусу, а якщо відповідного опису немає, повідомляє, що книжку не знайдено;
- рекомендації, оцінки книжок, пошук за обкладинкою чи цитатою з тексту та повні тексти книжок поза межами системи.

## Корпус даних

[CMU Book Summary Dataset](https://www.cs.cmu.edu/~dbamman/booksummaries.html) (D. Bamman, N. A. Smith, 2013). Це 16 559 книжок з описами сюжетів, назвою, автором, датою публікації та жанрами. Описи вилучено з Вікіпедії, метадані зіставлено з Freebase.

Для проєкту відібрано 9 216 книжок, у яких заповнені всі поля, а опис містить не менше 100 символів. Описи поділено на 20 609 чанків по 400 токенів із перекриттям 80 токенів. Докладніше в [data card](reports/lab-2/data-card.md).

Ліцензія даних: [CC BY-SA 3.0 US](https://creativecommons.org/licenses/by-sa/3.0/us/), як заявлено авторами набору. Похідні матеріали (відібрані документи, чанки) супроводжуються тією самою ліцензією, посиланням на джерело та описом змін, див. [data/processed/README.md](data/processed/README.md).

## Технологічний стек

| Компонент | Вибір |
|---|---|
| Мова програмування | Python 3.10 або новіший |
| Векторне сховище | Chroma |
| Модель ембедингів | BAAI/bge-small-en-v1.5 |
| Модель генерації | Llama 3.2 3B через Ollama |
| Інтерфейс | командний рядок, модуль argparse |
| Чанкування | SentenceSplitter з LlamaIndex |

## Встановлення

1. Перевірте версію Python, потрібен 3.10 або новіший:

   ```bash
   python --version
   ```

2. Клонуйте репозиторій і перейдіть до його каталогу:

   ```bash
   git clone <URL_репозиторію>
   cd rag-project-sydorenko
   ```

3. Створіть і активуйте віртуальне середовище:

   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # Linux або macOS
   source .venv/bin/activate
   ```

4. Встановіть PyTorch для CPU (без цього кроку pip завантажить версію з CUDA на кілька гігабайтів):

   ```bash
   pip install --index-url https://download.pytorch.org/whl/cpu torch
   ```

5. Встановіть бібліотеки проєкту (підготовка даних, ембединги, векторне сховище):

   ```bash
   pip install -r requirements.txt
   ```

   Для генерації в наступних лабораторних додатково знадобиться `pip install ollama`.

6. Встановіть [Ollama](https://ollama.com/download) і завантажте модель генерації (близько 2 ГБ):

   ```bash
   ollama pull llama3.2:3b
   ```

7. Перевірте встановлення:

   ```bash
   python -c "import chromadb, sentence_transformers, ollama; print('ok')"
   ollama list
   ```

Модель ембедингів завантажується з Hugging Face Hub під час першого використання і кешується в каталозі `models/` (не потрапляє в git). Версії бібліотек зафіксовано у файлі `requirements.txt`.

## Підготовка даних

Команди виконуються з кореня репозиторію в активованому середовищі (PowerShell). Результатом є файл `data/processed/chunks.jsonl` з чанками.

1. Завантажте та розпакуйте початковий набір:

   ```powershell
   New-Item -ItemType Directory -Force data/raw | Out-Null
   curl.exe -L -o data/raw/booksummaries.tar.gz https://www.cs.cmu.edu/~dbamman/data/booksummaries.tar.gz
   tar -xzf data/raw/booksummaries.tar.gz -C data/raw
   ```

   Файл `booksummaries.txt` з'явиться в `data/raw/booksummaries/`.

2. Етап 1. Визначення кодування, очищення тексту, запис у JSONL (`data/interim/cleaned.jsonl`):

   ```powershell
   python src/ingestion/stage1_normalize.py --src data/raw/booksummaries/booksummaries.txt
   ```

3. Етап 2. Фільтрація записів (`data/processed/documents.jsonl`, 9 216 документів):

   ```powershell
   python src/ingestion/stage2_filter.py
   ```

4. Чанкування. Готовий файл `data/processed/chunks.jsonl` (20 609 чанків) і статистика `data/processed/chunk_stats.json`:

   ```powershell
   python -m src.ingestion.chunk --size 400 --overlap 80
   ```

5. За потреби підрахуйте найчастотніші слова корпусу (`data/processed/top_words.json`):

   ```powershell
   python src/ingestion/top_words.py
   ```

Для чанкування токенайзер моделі BAAI/bge-small-en-v1.5 завантажується з Hugging Face Hub через адаптер `src/embeddings/tokenizer.py`, потрібне підключення до інтернету. Скрипти з `src/` запускаються як модулі (`python -m src....`) з кореня репозиторію. Для Linux або macOS замініть команди першого кроку на `mkdir -p data/raw` і `curl -L -o ...`.

Усі параметри мають значення за замовчуванням і змінюються аргументами командного рядка (`--help`).

## Векторний індекс

Чанки кодуються моделлю BAAI/bge-small-en-v1.5 (вектори розмірності 384) і записуються в Chroma разом з метаданими чанка (`doc_id`, `chunk_index`, `title`, `author`, `date`, `genres`). Індекс зберігається локально в `data/index/chroma/` і не потрапляє в git.

Побудова колекції з базовими налаштуваннями Chroma:

```powershell
python -m src.indexing.build_index --config tests/collection-configs/default.json
```

Запис іде пакетами по 512 чанків (`--batch-size`), у лог виводиться прогрес. Аргумент `--recreate` видаляє колекцію перед створенням.

Колекції для експериментів з параметрами HNSW описано в [tests/collection-configs](tests/collection-configs/README.md):

```powershell
python -m src.indexing.build_index --config tests/collection-configs/cosine_accurate.json
```

Статистика кожної колекції (кількість векторів, розмірність, параметри HNSW, час побудови) записується в `tests/experiments/<колекція>/index_stats.json`.

## Сервер Chroma і розмір індексу

Розмір індексу на диску (вся папка і окремі файли):

```powershell
"{0:N1} МБ" -f ((Get-ChildItem data/index/chroma -Recurse -File | Measure-Object Length -Sum).Sum / 1MB)
Get-ChildItem data/index/chroma -Recurse -File | Sort-Object Length -Descending | Select-Object -First 5 FullName, Length
```

Основну частину займає `chroma.sqlite3` (вектори, тексти, метадані), файли графа HNSW лежать у підкаталогах з UUID сегментів.

## Пошук і оцінювання

Пошук найближчих чанків за запитом (k та колекція задаються аргументами):

```powershell
python -m src.retrieval.search "boy wizard goes to a school of magic" -k 5 --collection books_default
```

Результати впорядковані за зростанням відстані (менше значення означає ближчий чанк), для кожного виводяться `chunk_id`, `doc_id`, відстань і назва книжки. Шкала відстані залежить від метрики колекції: `l2` дає квадрат евклідової відстані, `cosine` дає 1 − косинусна подібність, тому відстані з різних колекцій між собою не порівнюються. Аргумент `--json` дає вивід у JSON.

Оцінювальний набір із 22 пар «запит — релевантний чанк» лежить у [tests/eval-set.jsonl](tests/eval-set.jsonl), пояснення до запитів у [tests/eval-set.md](tests/eval-set.md).

Recall@k для однієї колекції (рахується за чанком і за книжкою):

```powershell
python -m src.evaluation.recall -k 5 --collection books_default --out tests/experiments/books_default/recall@5.json
```

Порівняння всіх конфігурацій для k = 5 і k = 10. Колекції обробляються послідовно:

```powershell
python -m src.evaluation.run_experiments
python -m src.evaluation.run_experiments --configs tests/collection-configs/default.json --collection books_default
```

Результати записуються в `tests/experiments/<колекція>/recall@k.json` і `tests/experiments/summary.json`, опис і зведені таблиці в [tests/experiments/README.md](tests/experiments/README.md). На оцінювальному наборі базова конфігурація Chroma дає Recall@5 = Recall@10 = 0,86 за чанком і 0,95 за книжкою, що збігається з точним пошуком.

Перевірка контрактів адаптерів (потрібна побудована колекція `books_default`):

```powershell
python -m unittest tests.test_contracts
```

hnswlib на Windows не записує файли індексу за шляхом з кирилицею, тому скрипти слід запускати з кореня репозиторію: адаптер передає в Chroma відносний шлях `data/index/chroma`.

## Структура репозиторію

```
rag-project-sydorenko/
├── src/
│   ├── ingestion/   підготовка даних: очищення, фільтрація, чанкування
│   ├── embeddings/  контракти та адаптери токенайзера й моделі ембедингів, кеш моделі
│   ├── vectorstore/ контракт і адаптер векторного сховища Chroma
│   ├── indexing/    побудова векторного індексу
│   ├── retrieval/   пошук найближчих чанків
│   ├── evaluation/  Recall@k та експерименти з конфігураціями
│   └── settings.py  спільні налаштування (модель, шляхи)
├── tests/
│   ├── eval-set.jsonl      оцінювальний набір (пояснення в eval-set.md)
│   ├── test_contracts.py   перевірка контрактів адаптерів
│   ├── collection-configs/ конфігурації колекцій Chroma
│   └── experiments/        результати експериментів
├── models/          кеш моделі ембедингів (не в git)
├── data/
│   ├── raw/         початковий набір
│   ├── interim/     проміжний очищений корпус
│   ├── processed/   документи, чанки, статистика
│   ├── index/       векторний індекс Chroma (не в git)
│   └── experiments/ статистика порівняння параметрів чанкування
├── config/          файли конфігурації
├── reports/         звіти та data card
├── requirements.txt
└── README.md
```

## Етапи проєкту

Кожна лабораторна робота фіксується тегом `lab-N`.

| Тег | Етап | Стан |
|---|---|---|
| `lab-1` | Проєктування: сценарій, корпус, стек, архітектура, репозиторій | виконано |
| `lab-2` | Збір і підготовка даних | виконано |
| `lab-3` | Векторні представлення та індекс | виконано |
| `lab-4` | Пошук і генерація | заплановано |
| `lab-5` | Тестування | заплановано |
