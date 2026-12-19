# Доповнення глибини за LiDAR і камерою

Починати читання моделі варто з [model.py](src/fusion3d/model.py). У цьому файлі
міститься вся фінальна CNN: `DepthBackbone` оцінює початкову глибину,
`DepthCompletion.forward` уточнює її за RGB і вимірами LiDAR. Файл імпортує лише PyTorch.
Входи, нормування та форми тензорів описані на початку; модель містить 628472 параметри.

## Структура

```text
src/fusion3d/
  model.py           фінальна архітектура CNN
  training/          цикл навчання, конфігурація, чекпоінти, збереження на HF
  inference/         консольний запуск готових ваг і послідовностей кадрів
  evaluation/        MAE/RMSE, інтерполяція та порівняння на dev/test
  data/              KITTI: завантаження, підготовка та Dataset
  report/            SymPy-перевірки, рисунки й відео Matplotlib
  utils/             файли, геометрія камери, PLY, перенесення batch на пристрій
report/              Typst, бібліографія, шрифти, рисунки й числові джерела
configs/             параметри навчання та адреси джерел даних
```

Підтримується фінальна архітектура. Старі експериментальні варіанти й синтетичне
прорідження еталона прибрані. Сумісність імен параметрів готових ваг реалізована
окремо в `training/checkpoint.py`; вона не змінює значень ваг або прогнозів.
Попередні експерименти й робочі матеріали збережені окремим локальним дампом.

## Запуск готової моделі

Linux x86_64, mise, Python 3.13. Lockfile містить CUDA-версію PyTorch, яка працює
також на CPU. Для CUDA потрібен сумісний NVIDIA-драйвер.

```bash
mise trust
mise run sync
mise run demo --frames 5 --device auto --exports depth,images --show
mise run demo --frames 5 --exports views --show
mise run demo --help
```

Дані й ваги не входять до Git. У репозиторії комплект шукається в `outputs/submission`.
У розпакованому комплекті перейти до `code/` та додати `--bundle ..`.
Задача mise всередині виконує `uv run --frozen python -m fusion3d`.

| Прапор | Призначення |
|---|---|
| `--bundle PATH` | Каталог даних і ваг; типово `outputs/submission` |
| `--output PATH` | Порожній каталог результатів; типово новий каталог у bundle |
| `--frames IDS` | `all` або номери/ID через кому: `5,225,441` |
| `--device auto/cpu/cuda` | Пристрій обчислень |
| `--threads N` | CPU-потоки; типово 4 |
| `--exports LIST` | `depth,images,cloud,views` через кому або `all`; типово depth,images |
| `--warmup N` | Прогрівні проходження перед заміром; типово 0 |
| `--repeat N` | Вимірювані проходження без зміни ваг; типово 1 |
| `--show` | Відкрити PNG стандартним переглядачем через xdg-open |

`depth` зберігає NPY у метрах; `images` – карти й порівняння; `cloud` – повний PLY;
`views` – вигляди хмари та порівняння з реальним LiDAR. Порожні ділянки не домальовуються.
`summary.json` містить час CNN окремо від експорту; заміри CUDA синхронізуються.
Для швидкого запуску без рисунків використовуйте `--exports depth`.

## Навчання та оцінювання

Навчання на цьому лептопі не запускати. На віддаленому GPU потрібні повний KITTI
і, за потреби донавчання, початкові ваги RGB+LiDAR у полі `init_checkpoint`.
Без початкових ваг навчання починається з випадкової ініціалізації.
Для завантаження спочатку [зареєструйтеся на KITTI](https://www.cvlibs.net/datasets/kitti/user_login.php)
і зазначте мету використання даних. Скопіюйте `mise.local.example.toml` у
`mise.local.toml` та внесіть отримані адреси в секцію `[env]`. Локальний файл
ігнорується Git; mise передає значення задачам як змінні середовища.

`KITTI_ANNOTATED_URL`, `KITTI_VELODYNE_URL` і `KITTI_SELECTION_URL` – адреси
відповідних ZIP-архівів. `KITTI_RAW_TEMPLATE` має містити `{recording}` і `{drive}`,
а `KITTI_CALIBRATION_TEMPLATE` – `{date}`: підготовка підставляє назви записів і дату.
Файли `configs/*-source.toml` містять лише назви цих змінних та параметри вибірки.

```bash
mise run prepare --selection
mise run prepare
# Лише на віддаленому GPU:
mise run train
mise run evaluate --m0 checkpoints/kitti-large-finetune/m0/best.pt --manifest data/prepared-kitti-large/manifest.json --output outputs/test
```

Оцінювання порівнює B1/B2/M0.
M0 має test MAE 0.254265 м, B2 – 0.342415 м на 251 кадрі. Це оцінка цілої моделі.
[Готові ваги](https://huggingface.co/kharma1/cv-lidar-camera-fusion/tree/9394f2702d5fd6046d3219954e457fe0457cec68/runs/kitti-large-finetune)
та [test-метрики](https://huggingface.co/kharma1/cv-lidar-camera-fusion/tree/79f936ebdbfaef33f79acb80657f0aa0051a9541/evaluations/kitti-large-finetune-test)
збережено на HF. Для резервування навчання: `--storage configs/huggingface.toml`, токен – у HF_TOKEN.

## Звіт і демонстрація

```bash
mise run math
mise run report
mise run prepare-sequence
mise run sequence --device cuda --output outputs/video-sequence
mise run video
```

`math` перевіряє формули, кількість параметрів і форми тензорів без навчання.
`report` компілює `report/report.typ` у `outputs/report.pdf` (потрібен Typst).
Матеріали звіту зберігаються локально, поза Git, і входять до комплекту для здачі.
Тести розробки до комплекту не включені.

`sequence` обробляє сусідні кадри незалежно; приймає `--input`, `--checkpoint`, `--output`, `--device`.
`video` рендерить послідовність, оберт хмари та метрики з готових прогнозів.
Приймає `--input`, `--predictions`, `--metrics`, `--output`, `--part all/sequence/orbit/metrics/join`.
Для монтажу потрібен справжній запис `OUTPUT/recording/terminal.mp4`; код його не імітує.
Потрібен FFmpeg. Оберт показує ближню частину хмари до 30 м; повний PLY зберігається до 80 м.
Метрики відео походять зі збереженого test-оцінювання, а не з демонстраційних fit-кадрів.

KITTI та ваги – CC BY-NC-SA 3.0. У невиміряних областях прогнозованої хмари можливі
помилкові поверхні; вона не є повною достовірною реконструкцією сцени.
