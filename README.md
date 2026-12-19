# Доповнення глибини за LiDAR і камерою

Студентський проєкт з комп’ютерного зору: CNN отримує RGB-зображення,
розріджену карту глибини LiDAR і маску вимірів та прогнозує щільну глибину.
За прогнозом і калібруванням камери програма будує кольорову хмару точок.
Використано реальні суміщені дані KITTI Depth Completion і KITTI Raw.

Автор: Khar-Ma2.


## Де читати модель

Уся архітектура міститься в [src/fusion3d/model.py](src/fusion3d/model.py).
`DepthBackbone` відновлює початкову глибину за LiDAR і маскою,
`DepthCompletion` уточнює її за RGB та локальними вимірами.
Мережа містить 628472 параметри. Згортки й інші стандартні операції взято
з PyTorch; структура та зв’язки між ними визначені в цьому файлі.
Функції й класи документовані українською.

Порядок читання:

1. `model.py`: `DepthCompletion.forward`, склад шарів у `__init__`, `DepthBackbone`.
2. `data/dataset.py`: форми входів, нормування, маски та аугментація.
3. `evaluation/metrics.py`: функція втрат і MAE/RMSE.
4. `training/engine.py`: оптимізація, валідація, вибір і збереження ваг.
5. `evaluation/benchmark.py`: порівняння CNN з інтерполяцією.

```text
src/fusion3d/
  model.py       шари й прямий прохід CNN
  data/          отримання KITTI, підготовка кадрів і Dataset
  training/      навчальний цикл, конфігурація, checkpoint і резервування на HF
  evaluation/    інтерполяція, метрики й оцінювання dev/test
  inference/     консольний прогноз, заміри часу та експорт
  report/        SymPy-перевірки, рисунки й відео Matplotlib
  utils/         геометрія камери, PLY, JSON, хеші й перенесення тензорів
configs/         параметри навчання, вибірки та назви змінних джерел
mise.toml        задачі запуску
mise.local.example.toml  приклад локальних адрес KITTI
```

У Git містяться програма, конфігурації та зафіксовані залежності.
Локальні каталоги `data/`, `report/`, `outputs/`, `checkpoints/` і файл
`mise.local.toml` ігноруються. `report/` у корені містить Typst-вихідник,
бібліографію, шрифти й рисунки; це окремий каталог від `src/fusion3d/report/`.
Тестів у репозиторії та комплекті здачі немає.

## Запуск готових ваг

Потрібні Linux x86_64 і mise. Python 3.13 та uv задаються в `mise.toml`.
Lockfile містить CUDA-версію PyTorch, яка працює також на CPU;
для CUDA потрібен сумісний драйвер NVIDIA. Перегляд через `--show`
потребує графічного сеансу та `xdg-open`.

Самого клону Git недостатньо для прогнозування: потрібен комплект даних
і ваг. У робочому каталозі він розташований у `outputs/submission`.

```bash
mise trust
mise run sync
mise run demo --frames 5 --device auto --exports depth,images --show
mise run demo --frames 5 --device auto --exports views --show
mise run demo --help
```

Якщо розпаковано комплект здачі, виконуйте команди з його каталогу `code/`,
передаючи `--bundle ..`:

```bash
mise run demo --bundle .. --frames 5 --device auto --exports depth,images --show
```

mise викликає `uv run --frozen python -m fusion3d` із заданими аргументами.
Демонстрація використовує одну готову модель M0; вибирати модель не потрібно.

| Прапор demo | Дія |
|---|---|
| `--bundle PATH` | Дані й ваги; типово `outputs/submission` |
| `--output PATH` | Порожній каталог результатів; типово створюється новий у bundle |
| `--frames IDS` | `all` або номери/повні ID через кому; у комплекті є `5,225,441` |
| `--device auto/cpu/cuda` | Пристрій; `auto` вибирає доступну CUDA, інакше CPU |
| `--threads N` | Кількість CPU-потоків PyTorch; типово 4 |
| `--exports LIST` | `depth,images,cloud,views` через кому або `all`; типово `depth,images` |
| `--warmup N` | Кількість прогрівних проходів; типово 0 |
| `--repeat N` | Кількість вимірюваних проходів на кадр; типово 1 |
| `--show` | Відкрити отриманий PNG стандартним переглядачем |

`depth` записує NPY у метрах; `images` – карти глибини, похибки та порівняння;
`cloud` – кольоровий PLY; `views` – 3D-вигляд і порівняння хмар LiDAR/CNN.
Для хмари використовується діапазон 0.5–80 м; ближній вигляд обмежено 30 м.
Порожні ділянки проєкції не домальовуються. Хмара показує прогноз видимих
поверхонь; правильність областей без еталона не підтверджена.

`summary.json` містить час CNN окремо від експорту. CUDA перед замірами
синхронізується. Для заміру без рендерингу рисунків:

```bash
mise run demo --frames 5 --device cuda --exports depth --warmup 1 --repeat 5
```

## Задачі mise

| Задача | Призначення |
|---|---|
| `sync` | Установлення залежностей із `uv.lock` |
| `demo` | Прогноз статичних кадрів та експорт |
| `prepare` | Підготовка KITTI; `--selection` готує початкову вибірку |
| `train` | Навчання на віддаленому GPU |
| `evaluate` | Оцінювання CNN і B1/B2 на повній dev/test-частині |
| `math` | Символьні й числові перевірки формул та форм тензорів |
| `report` | Компіляція локального Typst-звіту в PDF |
| `prepare-sequence` | Завантаження послідовних RGB/LiDAR-кадрів |
| `sequence` | Покадровий прогноз готової CNN для послідовності |
| `video` | Рендеринг фрагментів і монтаж демонстрації |

Для `demo`, `sequence`, `prepare-sequence` і `video` прапори показує
`mise run НАЗВА --help`. Аргументи `prepare`, `train` та `evaluate`
передаються Python-модулю; довідку можна відкрити командою
`mise exec -- uv run --frozen python -m fusion3d.training --help`
(або `fusion3d.data`, `fusion3d.evaluation`).

## KITTI та навчання

Для завантаження [зареєструйтеся на KITTI](https://www.cvlibs.net/datasets/kitti/user_login.php)
і зазначте мету використання. Скопіюйте `mise.local.example.toml` у
`mise.local.toml` та заповніть `[env]` отриманими адресами. Локальний файл
не комітиться; mise передає значення задачам як змінні середовища.

| Змінна | Джерело |
|---|---|
| `KITTI_ANNOTATED_URL` | Архів еталонних карт глибини |
| `KITTI_VELODYNE_URL` | Архів проєктованих вимірів LiDAR |
| `KITTI_SELECTION_URL` | Архів вибраних validation/test-кадрів |
| `KITTI_RAW_TEMPLATE` | Шаблон RGB-архіву з `{recording}` і `{drive}` |
| `KITTI_CALIBRATION_TEMPLATE` | Шаблон архіву калібрування з `{date}` |

`configs/*-source.toml` містять параметри вибірки й назви цих змінних,
а `data/sources.py` відповідає за отримання архівів. Навчальний цикл
працює вже з підготовленими NPZ і manifest.

```bash
mise run prepare --selection
mise run prepare
# Навчання запускати лише на віддаленому GPU, не на цьому лептопі:
mise run train --config configs/kitti-large-finetune.toml
mise run evaluate --m0 checkpoints/kitti-large-finetune/m0/best.pt --manifest data/prepared-kitti-large/manifest.json --output outputs/test-new
```

Конфігурація за замовчуванням починає нове навчання з випадкових ваг.
Для донавчання можна вказати `init_checkpoint` готової RGB+LiDAR CNN;
за зміни набору `init_manifest` дозволяє перевірити незмінність dev/test.
Наявний `last.pt` відновлюється лише за сумісних параметрів, коду й даних.
Резервування на HF вмикається через `--storage configs/huggingface.toml`,
токен береться зі змінної `HF_TOKEN`.

Опубліковані результати отримані раніше в Colab на T4 після донавчання
з власних попередніх ваг. Нове навчання з поточною початковою
ініціалізацією не гарантує відтворення тих самих чисел.

## Результати

Розбиття: 5000 fit / 203 dev / 251 test кадр, поїздки між частинами
не перетинаються. fit використовується для оновлення ваг, dev – для вибору
checkpoint, test – для підсумкового порівняння. Метрики наведено в метрах
на еталонних пікселях без вхідного виміру LiDAR.

B1 – найближчий сусід, B2 – лінійна інтерполяція з найближчим сусідом
поза її областю, M0 – готова RGB+LiDAR CNN.

| Метод | Dev MAE | Dev RMSE | Test MAE | Test RMSE |
|---|---:|---:|---:|---:|
| B1 | 0.497576 | 2.307147 | 0.375602 | 1.685221 |
| B2 | 0.493412 | 2.249030 | 0.342415 | 1.516705 |
| M0 | 0.321039 | 1.322058 | 0.254265 | 1.055011 |

Це оцінка цілої моделі; окремий внесок RGB цим порівнянням не визначається.
[Ваги M0](https://huggingface.co/kharma1/cv-lidar-camera-fusion/blob/9394f2702d5fd6046d3219954e457fe0457cec68/runs/kitti-large-finetune/m0/best.pt)
і [джерело test-метрик](https://huggingface.co/kharma1/cv-lidar-camera-fusion/tree/79f936ebdbfaef33f79acb80657f0aa0051a9541/evaluations/kitti-large-finetune-test)
збережені на HF.

## Звіт, відео та комплект здачі

Матеріали `report/` доступні локально та в `code/report/` комплекту здачі.
Для PDF потрібен Typst; шрифти включені.

```bash
mise run math
mise run report
```

`math` записує `report/math_checks.json`, `report` – `outputs/report.pdf`.
Самі перевірки не виконують навчання чи кроків оптимізатора.

Для нового прогнозу вже підготовленої послідовності:

```bash
mise run sequence --device cuda --output outputs/video-sequence-new
```

`sequence` приймає `--input`, `--checkpoint`, `--output`, `--device`;
каталог результатів має бути порожнім. За відсутності вхідних кадрів
їх готує `prepare-sequence` з локальними адресами KITTI.

Готове відео містить реальний CUDA-запуск у терміналі, 60 сусідніх
кадрів із входами та прогнозами, оберт 3D-хмари й анімацію метрик.
Демонстраційні кадри належать fit; числа якості взято з окремого оцінювання.
Модель обробляє кадри незалежно, без аналізу руху.

Для монтажу потрібен FFmpeg. `video` приймає `--input`, `--predictions`,
`--metrics`, `--output` і `--part all/sequence/orbit/metrics/join`.
Повний монтаж потребує справжнього запису `OUTPUT/recording/terminal.mp4`.
Приклад із наявними в робочому каталозі прогнозами й записом:

```bash
mise run video --predictions outputs/video-sequence --output outputs/video-final
```

У `outputs/` зберігаються PDF, відео, прогнози й результати перевірок.
`outputs/submission/` містить комплект здачі: код, вихідники звіту,
PDF, відео, демонстраційні дані, ваги та метрики.
`outputs/fusion3d-submission.zip` – архів комплекту;
поруч збережено його SHA-256. Ці файли не входять до Git.

KITTI та опубліковані ваги – CC BY-NC-SA 3.0. Походження й умови
використання даних наведено у `data/LICENSE.md` комплекту здачі.
