# Доповнення глибини за LiDAR і камерою

**Зміст**

- [Компоненти](#компоненти)
- [Модель і ваги](#модель-і-ваги)
- [Запуск програми](#запуск-програми)
- [Дані та навчання](#дані-та-навчання)
- [Звіт і відео](#звіт-і-відео)

Проєкт відновлює щільну глибину за RGB-зображенням і розрідженими вимірами
LiDAR із KITTI. Із прогнозованої глибини та калібрування камери будується
кольорова хмара точок. Автор – Khar-Ma2;


## Компоненти

Увесь код програми розташований у `src/fusion3d/`:

| Компонент | Призначення |
|---|---|
| [model.py](src/fusion3d/model.py) | Усі шари CNN та їх з’єднання. `DepthBackbone` оцінює початкову глибину, `DepthCompletion` уточнює її за RGB і LiDAR. У `__init__` оголошені шари, у `forward` – обчислення |
| [data/](src/fusion3d/data/) | Отримання та підготовка KITTI; `dataset.py` формує тензори, маски й аугментації |
| [training/](src/fusion3d/training/) | `engine.py` містить цикл навчання й вибір найкращих ваг; решта файлів – конфігурація, checkpoint і резервування на HF |
| [evaluation/](src/fusion3d/evaluation/) | `metrics.py` містить функцію втрат і MAE/RMSE; `benchmark.py` порівнює CNN з інтерполяцією |
| [inference/](src/fusion3d/inference/) | Консольний прогноз для окремих кадрів і послідовності, заміри часу та експорт |
| [report/](src/fusion3d/report/) | Перевірки математики через SymPy, рисунки й монтаж відео Matplotlib |
| [utils/](src/fusion3d/utils/) | Геометрія камери, PLY, JSON, хеші та перенесення тензорів на пристрій |

Читати код зручно в порядку: `model.py` → `data/dataset.py` →
`evaluation/metrics.py` → `training/engine.py` → `evaluation/benchmark.py`.
Функції документовані українською. Параметри запусків лежать у `configs/`,
команди – у `mise.toml`.

## Модель і ваги

Фінальна модель **M0** – CNN із 628472 параметрами на стандартних шарах PyTorch.
Входи: RGB `[B,3,H,W]` у масштабі 0–1, глибина `[B,1,H,W]`, поділена на 80 м,
і маска вимірів. Вихід – щільна глибина в тому самому нормуванні.
Висота й ширина мають бути кратними 8.

[Картка моделі на Hugging Face](https://huggingface.co/kharma1/cv-lidar-camera-fusion) ·
[Готові ваги best.pt](https://huggingface.co/kharma1/cv-lidar-camera-fusion/blob/d983a611ea827b097cf6a75ef7f37cc0e053fe87/runs/kitti-large-finetune/m0/best.pt).
Локально ваги лежать у `outputs/submission/weights/m0-best.pt`.

На 251 test-кадрі MAE становить 0.254265 м, RMSE – 1.055011 м;
MAE лінійної інтерполяції – 0.342415 м. Це порівняння моделі загалом,
яке не визначає окремого внеску RGB. KITTI та ваги – CC BY-NC-SA 3.0.

## Запуск програми

Потрібні Linux x86_64 і mise. Python 3.13 та uv задаються в `mise.toml`;
PyTorch працює на CPU або CUDA за наявності сумісного NVIDIA-драйвера.
Дані й ваги не входять до Git: для демонстрації потрібен комплект
`outputs/submission`. Із розпакованого комплекту запускайте з `code/`,
додаючи до `demo` прапор `--bundle ..`.

```bash
mise trust
mise run sync
mise run demo --frames 5 --device auto --exports depth,images --show
mise run demo --frames 5,225,441 --device cuda --exports all
mise run demo --frames 5 --device cuda --exports depth --warmup 1 --repeat 5
mise run demo --help
```

`--frames` вибирає кадри, `--device` – auto/cpu/cuda, `--threads` – CPU-потоки,
`--output` – порожній каталог результатів. `--exports` приймає `depth` (NPY),
`images` (PNG), `cloud` (PLY), `views` (вигляди хмари) через кому або `all`.
`--warmup` і `--repeat` керують замірами часу. `--show` відкриває PNG через
`xdg-open`; без графічного сеансу приберіть цей прапор.

## Дані та навчання

Після [реєстрації на KITTI](https://www.cvlibs.net/datasets/kitti/user_login.php)
скопіюйте `mise.local.example.toml` у `mise.local.toml` і заповніть адреси.
Для `KITTI_RAW_TEMPLATE` збережіть `{recording}` і `{drive}`,
для `KITTI_CALIBRATION_TEMPLATE` – `{date}`. Локальний файл ігнорується Git;
`configs/*-source.toml` містять лише назви змінних та параметри вибірки.

```bash
cp mise.local.example.toml mise.local.toml
# Заповніть mise.local.toml перед завантаженням.
mise run prepare --selection
mise run prepare
# Навчання – лише на віддаленому GPU, не на цьому лептопі:
mise run train --config configs/kitti-large-finetune.toml
mise run evaluate --m0 checkpoints/kitti-large-finetune/m0/best.pt --manifest data/prepared-kitti-large/manifest.json --output outputs/test-new
```

Розбиття: 5000 fit / 203 dev / 251 test кадр, без спільних поїздок між частинами.
Конфігурація задає епохи, batch, crop, learning rate і ліміт часу;
результати навчання записуються в `checkpoints/kitti-large-finetune/m0/`.
`best.pt` обирається за dev MAE, `last.pt` дозволяє відновити сумісний запуск.
Для резервування на HF додайте `--storage configs/huggingface.toml` і задайте `HF_TOKEN`.

Поточна конфігурація починає нове навчання з випадкових ваг; для донавчання
можна задати `init_checkpoint`. Опублікована модель донавчалася з власних
попередніх ваг у Colab на T4, тому новий запуск не гарантує тих самих метрик.

## Звіт і відео

Кореневий `report/` містить Typst, бібліографію, шрифти та рисунки.
Він зберігається локально й у комплекті здачі, поза Git;
програмний модуль `src/fusion3d/report/` входить до репозиторію.
Для PDF потрібен Typst, для монтажу відео – FFmpeg.

```bash
mise run math
mise run report
# За відсутності послідовності спочатку виконайте mise run prepare-sequence.
mise run sequence --device cuda --output outputs/video-sequence-new
# Для наявних прогнозів і справжнього запису термінала:
mise run video --predictions outputs/video-sequence --output outputs/video-final
```

Відео містить CUDA-запуск, входи й прогнози 60 сусідніх fit-кадрів,
оберт 3D-хмари та метрики окремого test-оцінювання. Для монтажу потрібен
справжній запис `OUTPUT/recording/terminal.mp4`.

`outputs/` містить результати запусків, PDF і відео; `outputs/submission/` –
комплект із кодом, даними, вагами й звітом;
`outputs/fusion3d-submission.zip` – його архів. Ці артефакти не комітяться.
