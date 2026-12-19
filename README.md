# Доповнення глибини за LiDAR і камерою

**Зміст**

- [Компоненти](#компоненти)
- [Модель](#модель)
- [Запуск](#запуск)
- [Підготовка даних і навчання](#підготовка-даних-і-навчання)

Програма відновлює щільну глибину за RGB-зображенням і розрідженими вимірами
LiDAR із KITTI та будує кольорову хмару точок.

## Компоненти

Увесь код програми розташований у `src/fusion3d/`:


| Компонент                               | Призначення                                                                                                                                                                |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [model.py](src/fusion3d/model.py)       | Усі шари CNN та їхні зв’язки. `DepthBackbone` оцінює початкову глибину, `DepthCompletion` уточнює її за RGB і LiDAR. У `__init__` оголошені шари, у `forward` – обчислення |
| [data/](src/fusion3d/data/)             | Отримання й підготовка KITTI; `dataset.py` формує тензори, маски та аугментації                                                                                            |
| [training/](src/fusion3d/training/)     | `engine.py` містить цикл навчання та вибір ваг; інші модулі відповідають за конфігурацію, checkpoint і резервування на HF                                                  |
| [evaluation/](src/fusion3d/evaluation/) | `metrics.py` містить функцію втрат і MAE/RMSE, `benchmark.py` порівнює CNN з інтерполяцією                                                                                 |
| [inference/](src/fusion3d/inference/)   | Консольний прогноз, обробка послідовності, заміри часу та експорт                                                                                                          |
| [report/](src/fusion3d/report/)         | Символьні перевірки через SymPy, побудова рисунків і монтаж відео Matplotlib                                                                                               |
| [utils/](src/fusion3d/utils/)           | Геометрія камери, PLY, JSON, хеші та перенесення тензорів на пристрій                                                                                                      |


Читати код зручно в порядку: `model.py` → `data/dataset.py` →
`evaluation/metrics.py` → `training/engine.py` → `evaluation/benchmark.py`.
Функції документовані українською. Параметри експерименту містяться в
[configs/](configs/), задачі запуску – у [mise.toml](mise.toml),
залежності – у [pyproject.toml](pyproject.toml) та [uv.lock](uv.lock).

## Модель

M0 – CNN із 628472 параметрами на стандартних шарах PyTorch.
Входи: RGB `[B,3,H,W]` у масштабі 0–1, глибина `[B,1,H,W]`, поділена на 80 м,
і маска вимірів. Вихід – щільна глибина в тому самому нормуванні.
Висота й ширина мають бути кратними 8.

[Картка моделі на HF](https://huggingface.co/kharma1/cv-lidar-camera-fusion) ·
[Готові ваги](https://huggingface.co/kharma1/cv-lidar-camera-fusion/blob/d983a611ea827b097cf6a75ef7f37cc0e053fe87/runs/kitti-large-finetune/m0/best.pt).

## Запуск

Потрібні Linux x86_64 і mise. Версії Python та uv задаються в `mise.toml`;
PyTorch працює на CPU або CUDA із сумісним NVIDIA-драйвером.
`--bundle` приймає шлях до підготовлених даних і ваг, `--frames` вибирає
кадри, `--device` – пристрій. Режими `--exports`: `depth` (NPY),
`images` (PNG), `cloud` (PLY), `views` (вигляди хмари), через кому або `all`.
`--show` відкриває PNG стандартним переглядачем у графічному сеансі.

```bash
mise trust
mise run sync
mise run demo --bundle /path/to/bundle --frames 5 --device auto --exports depth,images --show
mise run demo --bundle /path/to/bundle --frames 5,225 --device cuda --exports all
mise run demo --bundle /path/to/bundle --frames 5 --device cuda --exports depth --warmup 1 --repeat 5
mise run demo --help
```

Замість `/path/to/...` вкажіть власні шляхи. Для послідовності кадрів:

```bash
mise run sequence --input /path/to/sequence --checkpoint /path/to/best.pt --output /path/to/predictions --device cuda
```

## Підготовка даних і навчання

Для отримання KITTI потрібна [реєстрація на офіційному сайті](https://www.cvlibs.net/datasets/kitti/user_login.php).
Назви змінних середовища з адресами архівів наведені в
[mise.local.example.toml](mise.local.example.toml). Шаблон RGB-архіву
використовує `{recording}` і `{drive}`, калібрування – `{date}`.
Конфігурації `configs/*-source.toml` задають вибірку та назви цих змінних;
навчальний цикл читає вже підготовлені дані.

```bash
mise run prepare --selection
mise run prepare
# Навчання запускати лише на віддаленому GPU, не на цьому лептопі.
mise run train --config configs/kitti-large-finetune.toml
mise run evaluate --m0 /path/to/best.pt --manifest /path/to/manifest.json --output /path/to/evaluation
```

У `configs/kitti-large-finetune.toml` задаються дані, каталог результатів,
епохи, batch, crop, learning rate та ліміт часу. `best.pt` обирається за dev MAE;
`last.pt` дозволяє відновити сумісний запуск. Для резервування на HF додайте
`--storage configs/huggingface.toml` і задайте `HF_TOKEN`.
Поточна конфігурація починає навчання з випадкових ваг;
для донавчання можна задати `init_checkpoint`.

**Примітка.** У роботі над проєктом частково використовувався Codex, насамперед  
для правок та  написання коментарів до коду, формування відеодемонстрації та медіафайлів звіту   
та визначення навчальної траєкторії.