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
