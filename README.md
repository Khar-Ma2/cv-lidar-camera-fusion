# Доповнення глибини за даними LiDAR і камери

Студентський проєкт з комп’ютерного зору. Власна CNN оцінює щільну карту глибини
за RGB і sparse LiDAR та перетворює її на кольорову хмару точок. Використано
стандартні шари PyTorch; готова стороння модель не завантажується.

M0 отримує RGB+LiDAR. M1 має той самий граф і занулений RGB-вхід.
Обидві моделі містять 628472 параметри. На 251 test-кадрі MAE M0 — 0.254265 м,
M1 — 0.254732 м, B2 — 0.342415 м. Виграш RGB малий, статистичну стійкість не доведено.

## Запуск

Linux, Python 3.13, mise. Lockfile містить PyTorch з CUDA 13.0; він підтримує
і CPU. Для GPU потрібен сумісний NVIDIA-драйвер; на CPU драйвер не потрібний.

```bash
mise trust
mise run sync
mise run demo --model m0 --frames 5 --device auto --exports depth,images --show
```

У репозиторії `--bundle` типово вказує на `outputs/submission`. Дані й ваги
не входять до Git. У розпакованому комплекті перейти до `code/` і додати
`--bundle ..`. Ваги також доступні на [Hugging Face](https://huggingface.co/kharma1/cv-lidar-camera-fusion).

Задача має власні аргументи mise, а всередині запускає
`uv run --frozen python -m fusion3d`. Власного GUI або сервера немає.

| Прапор | Типово | Призначення |
|---|---|---|
| `--bundle PATH` | `outputs/submission` | Дані й ваги з перевіркою SHA-256 |
| `--output PATH` | Новий `demo-output/run-TIMESTAMP` | Порожній каталог результатів |
| `--model m0/m1/both` | `m0` | Модель з RGB, без RGB або обидві |
| `--frames IDS` | `all` | Номери або повні ID через кому: `5,225,441` |
| `--device auto/cpu/cuda` | `auto` | Пристрій forward |
| `--threads N` | `4` | CPU-потоки PyTorch |
| `--exports LIST` | `depth,images` | `depth`, `images`, `cloud`, `views` через кому або `all` |
| `--warmup N` | `0` | Прогрівні forward перед замірами |
| `--repeat N` | `1` | Вимірювані forward на кадр без зміни ваг |
| `--show` | Вимкнено | Відкрити перший PNG стандартним переглядачем |
| `--help` | — | Довідка задачі без inference |

`depth` зберігає NPY у метрах; `images` — вхід, прогноз, еталон та похибку у PNG;
`cloud` — повний PLY; `views` — повна хмара з однаковим масштабом осей,
порівняння реального LiDAR і прогнозу з однакової віртуальної камери
(`cloud-comparison.png`) та окремий ближній план до 30 м (`cloud-near.png`).
Білі пікселі означають відсутність видимої точки; поверхні не домальовуються. Рисунок показує не більше 100000
точок, PLY містить усі валідні точки. `--show` потребує `images` або `views`
та графічного середовища з `xdg-open`. Явно заданий `--output` має бути порожнім,
щоб не змішувати новий запуск зі старими файлами. Ctrl+C зупиняє програму.

```bash
mise run demo --model both --frames 5,225 --exports all --show
mise run demo --model m0 --frames 5 --device cuda --exports depth --warmup 1 --repeat 5
mise run demo --help
```

`summary.json` містить параметри та окремі часи CNN й експорту. FPS стосується
тільки forward після прогріву, якщо його задано; читання, перенесення та експорт
до FPS не входять. Під час CUDA-замірів виконується синхронізація.

## Навчання й дані

Навчання виконане в Colab на T4; на цьому лептопі навчання не запускати.
Код циклу — `training/engine.py`, модель — `models/refiner.py` і `models/multiscale.py`,
параметри фінального донавчання — `configs/kitti-large-finetune.toml`.
Початкові ваги цього донавчання походять із попереднього експерименту проєкту,
а не зі сторонньої pretrained-моделі. Для повторення потрібні ці ваги та повний датасет.

На віддаленій машині дані готуються командами `mise run prepare --selection`
та `mise run prepare`. URL архівів задані в `configs/*-source.toml`, за інтерфейсом
`data/sources.py`. Демонстраційні три fit-кадри не замінюють повний набір.

```bash
# Лише віддалений GPU та повні дані:
mise run train --model both
mise run evaluate --m0 checkpoints/kitti-large-finetune/m0/best.pt \
  --m1 checkpoints/kitti-large-finetune/m1/best.pt \
  --manifest data/prepared-kitti-large/manifest.json --output outputs/test
```

`best.pt` вибрано за найменшою dev MAE. В обох фінальних прогонів це епоха 10.
Підсумкові [ваги](https://huggingface.co/kharma1/cv-lidar-camera-fusion/tree/9394f2702d5fd6046d3219954e457fe0457cec68/runs/kitti-large-finetune)
та [test-метрики](https://huggingface.co/kharma1/cv-lidar-camera-fusion/tree/79f936ebdbfaef33f79acb80657f0aa0051a9541/evaluations/kitti-large-finetune-test)
збережені на HF. Опційне резервування під час навчання: `--storage configs/huggingface.toml`;
HF_TOKEN передається через середовище або Colab Secrets.

## Звіт

Математичні приклади перевіряє `mise run math`: SymPy для похідних,
NumPy для метрик і CPU forward для звірки згортки та кількості параметрів.
`mise run report` компілює локальний `docs/report.typ` через Typst у `outputs/report.pdf`.
Документація й тести залишаються локальними, поза Git; Typst-вихідник входить до комплекту для здачі.

Три демонстраційні кадри є fit-даними. У повній 3D-хмарі можливі помилкові
поверхні поза областю еталона; це ілюстрація прогнозу, а не повна достовірна реконструкція.
KITTI та опубліковані ваги мають ліцензію CC BY-NC-SA 3.0; умови й авторство даних —
[на сторінці KITTI](https://www.cvlibs.net/datasets/kitti/).

## Послідовні кадри та відео

Для відео завантажено 60 сусідніх RGB/LiDAR-кадрів поїздки fit (№5–64).
Модель обробляє кожен кадр незалежно; часової моделі або аналізу руху немає.

```bash
mise run prepare-sequence
mise run sequence --device cuda --output outputs/video-sequence
mise run video
```

`prepare-sequence` завантажує тільки потрібні файли офіційних архівів через HTTP Range.
URL беруться з конфігурації джерел. `sequence` приймає `--input`, `--checkpoint`,
`--output`, `--device` і зберігає прогнози без навчання. `video` приймає каталоги
`--input`, `--predictions`, `--output`, файл `--metrics` і `--part`:
`sequence`, `orbit`, `metrics`, `join` або `all`. Для монтажу в `--output/recording/terminal.mp4`
має бути справжній запис термінала; команда `video` його не імітує.

Відео містить запис CUDA-запуску, 6 секунд послідовних входів і прогнозів,
8 секунд оберту ближньої частини кольорової 3D-хмари (до 30 м) на 360° та 8 секунд анімованих графіків і таблиці.
Оберт відображає справжні координати точок із глибини й калібрування; для швидкості
показано 40000 точок, повний PLY збережено окремо. Відсутні поверхні не домальовуються.
Метрики останнього фрагмента походять із збереженого test-оцінювання на 251 кадрі,
а не з демонстраційної послідовності. Для рендерингу потрібен FFmpeg.
