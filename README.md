# fusion3d: злиття LiDAR і камери

Залікова робота з курсу «Комп'ютерний зір роботів». Компактна U-Net доповнює розріджену глибину
за RGB та LiDAR; M1 без RGB використовується для порівняння внеску камери.

Реалізовано підготовку D1 і імпорт зіставлених файлів KITTI, перевірку даних, sampler, мережу,
навчальний цикл CUDA з відновленням та оцінювання B1/B2/M1/M0. На віддаленій T4 пройшли
навчальні інтеграційні тести й прогони M0/M1 по 30 епох на офіційній підмножині KITTI.
Поточний експеримент використовує справжній проєктований LiDAR; D1 із синтетично
прорідженою глибиною для цих прогонів не використовується.
На сирому KITTI перевірено кроп RGB і K, досліджено часову компенсацію LiDAR та підготовлено
3D-порівняння трьох fit-кадрів. Матеріали очікують ручного приймання SC-K.
Авторські математичні реалізації залишаються окремим етапом ТЗ.

- [Стан підготовки до навчання](docs/PRETRAIN_STATUS.md)
- [Інструменти перевірки даних, геометрії та перенесення](docs/PRETRAIN_TOOLS.md)
- [Вибір реалізації моделі](docs/MODEL_CHOICE.md)
- [Технічне завдання](docs/TZ.md)
- [Підготовка та запуск на GPU-VPS](docs/GPU_VPS.md)
- [Навчання в Google Colab через GitHub](docs/COLAB.md)
- [Ваги й метрики на Hugging Face](https://huggingface.co/kharma1/cv-lidar-camera-fusion)
- [Порівняння B1/B2/M0/M1 на test](https://huggingface.co/kharma1/cv-lidar-camera-fusion/blob/main/evaluations/kitti-test/summary.md)
- [Математичний звіт](docs/MATH_REPORT.md)
- [Геометрія та 3D-перегляд](docs/GEOMETRY_REVIEW.md)
- [Математичні перевірки та приклади](docs/AUTHOR_CHECKS.md)
- [Перелік фінального приймання](docs/ACCEPTANCE.md)

## Локальні перевірки без навчання

```bash
mise trust
mise run sync
mise run check
mise run math
```

Навчання на цьому лептопі не запускати. Команда `train` вимагає CUDA; навчальні тести позначені `gpu`
і виключені з локального `mise run check`.

Математичні розрахунки й символьні перевірки зберігаються у відтворюваному коді.
`scripts/check_math.py` перевіряє кількість параметрів, MAC, похідну Softplus і pinhole-перетворення
через SymPy; результат — [docs/math_checks.json](docs/math_checks.json).
Ці перевірки доповнюють математичний опис у звіті; ручне дублювання операцій не вимагається.

## Дані

Для офіційної компактної підмножини KITTI з реальними вимірами LiDAR:

```bash
uv run --no-sync fusion3d data prepare-kitti-selection --config configs/kitti-selection-source.toml
uv run --no-sync fusion3d preflight --config configs/kitti-development.toml --data-only
```

URL завантаження задається в конфігурації джерела, окремо від навчальної конфігурації.
Для роботи з раніше підготовленим D1:

```bash
uv run --no-sync fusion3d data download
uv run --no-sync fusion3d data prepare
uv run --no-sync fusion3d data inspect
uv run --no-sync fusion3d preflight --config configs/development.toml --data-only
```

Дані, ваги й результати не комітяться. Маніфест містить стабільні ідентифікатори кадрів,
розбиття за поїздками та SHA-256. Формат реальних даних і підтверджень походження описано
в [інструкції GPU-VPS](docs/GPU_VPS.md).

## Порівняння модальностей із багатомасштабним злиттям

[Ноутбук Colab](notebooks/multiscale_colab.ipynb) запускає окремий експеримент
із випадковою ініціалізацією: RGB-only (`rgb`), LiDAR-only (`m1`) та RGB+LiDAR (`m0`).
У M0 два незалежні енкодери з каналами 8/16/32/64; на кожному рівні ознаки
конкатенуються та проходять згортку 1×1 до 16/32/64/128 каналів. Декодер використовує
злиті skip-ознаки. Окремі входи мають один енкодер 16/32/64/128 і такий самий декодер.
RGB-only не отримує ані розріджену глибину, ані маску валідності.

Мотиви окремих гілок та злиття на різних масштабах відомі з
[GuideNet](https://arxiv.org/abs/1908.01238) та [ENet/PENet](https://arxiv.org/abs/2103.00783).
Ця компактна конфігурація написана окремо на стандартних операціях PyTorch;
їхні модулі guided convolution, confidence fusion та propagation не реалізовані.

```bash
uv run python scripts/inspect_multiscale.py  # лише CPU forward, без градієнтів
# На віддаленому GPU:
python scripts/train_multiscale.py --config configs/kitti-multiscale.toml
```

План фіксується в HF до навчання. Усі варіанти мають однакові дані, crop, seed,
30 епох і розклад learning rate; чекпоінт вибирається за повним dev held MAE.
Кількість параметрів різниться й записується в плані; точна рівність ємності не заявляється.
Перевага M0 над обома контролями перевіряється після завершення всіх прогонів.
Test у цьому циклі не оцінюється, а висновок на одному dev-розбитті залишається попереднім.

Діагностика завершеного прогону:

```bash
uv run python scripts/analyze_multiscale.py
# На середовищі з підготовленим KITTI та відновленими чекпоінтами:
python scripts/diagnose_rgb.py --config configs/kitti-multiscale.toml --output outputs/kitti-multiscale-diagnostics --publish
python scripts/diagnose_context.py
```

[Підміни RGB](https://huggingface.co/kharma1/cv-lidar-camera-fusion/tree/main/diagnostics/kitti-multiscale-diagnostics)
показали залежність прогнозу M0 від зображення, але M1 має нижчий dev MAE.
[Аналіз навчання та ємності](https://huggingface.co/kharma1/cv-lidar-camera-fusion/tree/main/diagnostics/kitti-multiscale-analysis)
фіксує важливе обмеження: LiDAR-енкодер M0 вужчий за енкодер M1, тому вплив
RGB не відокремлено від зміни ємності. Для наступного порівняння потрібна
незмінна depth-основа та однакова конфігурація корекції з RGB і без нього.

## Обмежена серія уточнення глибини

```bash
# Віддалений GPU, підготовлений KITTI та відновлена checkpoints/kitti-multiscale/m1:
python scripts/train_refiners.py --max-iterations 2
```

Перша ітерація навчає невеликий residual-коректор над незмінною M1.
Другий варіант того самого коректора отримує постійний нульовий RGB — це контроль
з однаковою конфігурацією й числом параметрів. Обидва починають з точного прогнозу M1,
мають 20 епох і новий Adam. Початкова M1 залишається допустимим результатом вибору.

Якщо перша ітерація не знижує dev MAE щонайменше на 1% проти контролю й M1, друга додає
навчену просторову агрегацію дев'яти сусідніх значень базової глибини. Це власний
простий модуль на стандартних операціях PyTorch, а не відтворення DGDF/CSPN.
Після другої ітерації серія закінчується незалежно від результату. План і умова
переходу публікуються до навчання; test не оцінюється. Контроль зі справжнім RGB
називається `m0`, з нульовим — `m1`; обидва включають ту саму заморожену M1.
Ідеї residual refinement: [ScaffNet/FusionNet](https://arxiv.org/abs/2106.02994)
та [MSG-CHN](https://github.com/anglixjtu/msg_chn_wacv20).
