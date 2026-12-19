"""Build the project report as native Typst source and compile its PDF."""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import pypandoc

TEMPLATE = r"""#let info = json("metadata.json")
#set document(title: info.title, author: info.author, keywords: ("LiDAR", "RGB", "CNN", "KITTI"))
#set page(paper: "a4", margin: (left: 25mm, right: 18mm, top: 20mm, bottom: 20mm))
#set text(font: "Liberation Serif", size: 11pt, lang: "uk")
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")
#set table(stroke: 0.4pt + rgb("#c5ced8"), inset: 5pt)
#show heading.where(level: 1): set text(font: "Liberation Sans", size: 15pt, weight: "bold")
#show heading.where(level: 2): set text(font: "Liberation Sans", size: 12pt, weight: "bold")
#show raw: set text(font: "Liberation Mono", size: 8pt)
#show table: set text(size: 9pt)
#show link: set text(fill: rgb("#195478"))
#align(center)[
  #text(size: 13pt)[Національний технічний університет України]
  #linebreak()
  #text(size: 13pt)[«Київський політехнічний інститут імені Ігоря Сікорського»]
  #v(26mm)
  #text(font: "Liberation Sans", size: 19pt, weight: "bold")[ЗВІТ З ПРОЄКТУ]
  #v(7mm)
  #text(size: 13pt)[з дисципліни «Комп’ютерний зір роботів»]
  #v(13mm)
  #text(font: "Liberation Sans", size: 18pt, weight: "bold")[#info.title]
]
#v(22mm)
#align(right)[
  Виконав: #info.author #linebreak()
  Група: #info.group #linebreak()
  #v(5mm)
  Викладач: #info.teacher
]
#v(1fr)
#align(center)[Київ — 2026]
#pagebreak()
#set page(numbering: "1", number-align: center)
#counter(page).update(1)
#outline(title: [Зміст], depth: 2, indent: auto)
#pagebreak()
#include "body.typ"
"""

INTRO = """## Анотація

Розроблено програму доповнення глибини за кольоровим зображенням та розрідженими
вимірами LiDAR. Програма перевіряє вхідні файли, виконує пряме проходження компактної
CNN, формує карту глибини й кольорову хмару точок у системі камери. Для контролю
внеску RGB реалізовано дві зіставні моделі M0/M1 з однаковим графом. Навчання
завершено на реальних даних KITTI, фінальні ваги оцінено окремо на dev і test.
Математичний опис охоплює базові шари, уточнення глибини, функцію втрат, оптимізатор
та проєкційну геометрію. Виведення й числові приклади відтворюються кодом SymPy,
NumPy та PyTorch без локального навчання.

На test-наборі M0 отримала MAE 0.254265 м, M1 — 0.254732 м. CNN суттєво покращила
результат інтерполяції, проте виграш RGB малий. Звіт відокремлює цей результат
від недоведеної статистичної стійкості та правильної геометрії невиміряних поверхонь.

## Вимоги й склад програмного результату

Результатом є виконувана програма, її вихідний код, навчені ваги, демонстраційні
вхідні дані та відеозапис фактичної роботи. Для запуску готових моделей GPU не потрібна.
Навчальні операції у демонстрації відсутні. Повний цикл навчання доступний окремо
у вихідному коді та призначений для CUDA-середовища.

| Вимога | Реалізація та матеріал |
|---|---|
| Злиття камери та LiDAR | M0 використовує RGB, S і маску; M1 зануляє RGB |
| Власна конфігурація CNN | Depth-only база та компактний коректор, стандартні операції PyTorch |
| Навчена модель | Фінальні best checkpoint M0/M1 з перевіреними SHA-256 |
| Доповнення глибини й 3D | Карта camera-Z, кольоровий PLY, порівняльні та інтерактивні види |
| Докладна математика | Розділи M1–M15 і додаткові операції фактичного коректора |
| Відтворювані дані | Три кадри KITTI, manifest, калібрування, походження та хеші |
| Демонстрація | Реальний запуск браузерного інтерфейсу та inference, без озвучення |

## Програмна реалізація

### Модулі та потік даних

Програму написано Python 3.13. Обчислення CNN виконує PyTorch; дані й числові
перевірки використовують NumPy/SciPy, робота з RGB — Pillow, рисунки — Matplotlib.
Геометрія реалізована окремо від моделі. Це дозволяє перевірити camera-Z, кроп та
K незалежно від похибки прогнозу. Символьний стек використовується для звіту й
перевірок, а не як частина inference.

| Модуль | Призначення |
|---|---|
| `data/dataset.py` | Manifest, перевірка шляхів/хешів, маски, нормування та аугментації |
| `data/sources.py` | Інтерфейс отримання архівів, локальне та HTTPS-джерело |
| `models/multiscale.py` | Encoder–decoder depth-only бази |
| `models/refiner.py` | Residual, RGB-залежна локальна агрегація та sparse-контекст |
| `training/engine.py` | CUDA-навчання, dev-оцінювання та відновлення стану |
| `training/evaluation.py` | Спільні маски та оцінювання B1/B2/M0/M1 |
| `geometry/` | Калібрування KITTI, camera-Z, проєкція та зворотна проєкція |
| `viz/` | Рисунки, PLY-серіалізація та види хмари |
| `storage.py` | Окремий інтерфейс збереження ваг і результатів на HF |
| `web/`, `serve_demo.py` | Локальний інтерфейс перегляду й запуску реального inference |

Потік роботи: перевірка manifest і SHA-256 → завантаження RGB/S → побудова маски →
нормування → CNN → перехід до метрів → фільтр діапазону експорту → зворотна
проєкція за K → кольорова хмара та збереження результатів. Надходження з S3
інкапсульовано в підготовці даних, а навчальний цикл не містить завантаження датасету.
Код передається через GitHub, ваги й метрики — через HF.

### Інтерфейси та обробка помилок

CLI містить окремі команди підготовки даних, preflight, train, eval, infer та viz.
Браузерна демонстрація працює локально на `127.0.0.1`; її кнопка запускає окремий
процес `run_submission_demo.py`. Статус відображає події цього процесу, а не
змодельовану послідовність обчислень. Після завершення показуються фактичні
PNG та вибірка точок з обчислених карт глибини. Повний PLY зберігається окремо.

Помилки невідповідності хешу, розмірів, manifest, конфігурації чи checkpoint
припиняють обробку. Відсутні sparse-виміри й порожній еталон не трактуються як
коректний нульовий loss. Для датасету перевіряється відсутність перетину заїздів.
Прогноз має бути скінченним і невід'ємним. PLY повторно читається після запису.
Звичайний метричний infer має окрему перевірку калібрування; демонстраційний
preview явно зберігає незавершений статус приймання геометрії.

### Запуск комплекту

З кореня розпакованого комплекту:

```bash
cd code
uv sync --frozen
uv run python scripts/serve_demo.py --bundle ..
```

Відкрити `http://127.0.0.1:8765`, вибрати кадр і натиснути «Обробити три кадри».
Після завершення доступні карта глибини, 3D та test-таблиця. Перемикач M0/M1
показує зіставні результати. Спільна область еталона є діагностичною маскою,
а не доступною в реальному застосуванні маскою достовірності.

Для прямого запуску без браузера:

```bash
uv run python scripts/run_submission_demo.py --bundle .. --output ../demo-output/manual
```

Демонстраційна частина даних містить лише три fit-кадри. Оригінальний повний manifest
не змінено, щоб зберегти зв'язок із навченими вагами; інші кадри не матеріалізовані.
Для повторного повного навчання або test-оцінювання потрібно відновити відповідні
дані через конфігуровані джерела KITTI. Кнопка демонстрації цього не робить.

## Вхідні дані та ліцензія

До комплекту додано RGB, справжню sparse-глибину, еталон, K та manifest для трьох
кадрів заїзду `2011_09_26_drive_0009_sync`. Файли NPZ зберігають масиви `image`
(uint8 RGB), `sparse` та `target` (float32, метри). Нормування на 80 застосовується
при читанні, а не в цих збережених метрах. Сирі джерела й перетворення задокументовано.

Дані KITTI належать їхнім авторам і поширюються за
[CC BY-NC-SA 3.0](https://www.cvlibs.net/datasets/kitti/).
Демонстраційні дані — похідна підмножина з кропом та перетворенням у NPZ;
відповідні авторство, посилання та умови наведені в `data/LICENSE.md`.
Ваги мають ліцензію CC BY-NC-SA 3.0, зазначену в опублікованій картці моделі HF.
Ці умови не оголошуються автоматично ліцензією для всього авторського коду.

"""

OUTRO = """
## Відеодемонстрація

Файл `demonstration.mp4` є записом реального браузерного інтерфейсу програми.
У записі натискається кнопка обробки, запускаються фактичні прямі проходження
M0/M1, після чого показуються отримані карти та обертання кольорових хмар точок.
Окремий екран містить раніше обчислені метрики всіх 251 test-кадрів;
він не видається за повторне test-оцінювання трьох демонстраційних кадрів.
Синтетичного голосу й підмінених результатів у відео немає.

Відео записано Playwright безпосередньо з viewport Chromium, а FFmpeg перетворює
його в MP4/H.264 без прискорення відтворення. Журнал фактичного процесу та
послідовність дій збережені в `recording/`. Ці записи дозволяють пов'язати відео
з конкретними вхідними файлами, вагами та результатами inference.

### Інтерфейс фактичної програми

![Вхідні RGB та LiDAR перед запуском обробки.](figures/demo-inputs.png)

![Карта глибини після прямого проходження фінальної M0.](figures/demo-depth.png)

![Інтерактивна хмара точок; на знімку показана спільна область еталона.](figures/demo-cloud.png)

## Джерела

1. Geiger A., Lenz P., Urtasun R. Are we ready for Autonomous Driving? The KITTI Vision Benchmark
   Suite. CVPR, 2012. [KITTI](https://www.cvlibs.net/datasets/kitti/).
2. Geiger A., Lenz P., Stiller C., Urtasun R. Vision meets Robotics: The KITTI Dataset. IJRR,
   2013. [Raw data](https://www.cvlibs.net/datasets/kitti/raw_data.php).
3. KITTI Depth Completion: дані та протокол. [Офіційна
   сторінка](https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_completion).
4. Ronneberger O., Fischer P., Brox T. U-Net: Convolutional Networks for Biomedical Image
   Segmentation, 2015. [Стаття](https://arxiv.org/abs/1505.04597).
5. Ma F., Karaman S. Sparse-to-Dense: Depth Prediction from Sparse Depth Samples and a Single
   Image, 2018. [Стаття](https://arxiv.org/abs/1709.07492).
6. Wong A., Cicek S., Soatto S. Learning Topology from Synthetic Data for Unsupervised Depth
   Completion, 2021. [Стаття](https://arxiv.org/abs/2106.02994).
7. Kopf J., Cohen M., Lischinski D., Uyttendaele M. Joint Bilateral Upsampling, 2007.
   [Публікація](https://www.microsoft.com/en-us/research/publication/joint-bilateral-upsampling/).
8. PyTorch: Conv2d, interpolate, Adam. [Офіційна документація](https://docs.pytorch.org/docs/2.14/).
9. [Код проєкту](https://github.com/Khar-Ma2/cv-lidar-camera-fusion), [ваги й
   метрики](https://huggingface.co/kharma1/cv-lidar-camera-fusion).
10. [Typst](https://typst.app/docs/), [Playwright video
   recording](https://playwright.dev/python/docs/videos).

## Додаток: пошарові форми й кількість параметрів

Таблиця отримана hooks під час прямого проходження `sparse_residual` на crop 176×608,
B=1. Усі математичні перевірки та вихідні дані прикладів входять до комплекту коду.

"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/submission/report"))
    parser.add_argument("--author", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--teacher", required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    shutil.copytree("docs/figures", output / "figures", dirs_exist_ok=True)
    for source_name, figure_name in (
        ("inputs", "inputs"),
        ("depth-m0", "depth"),
        ("cloud-m0", "cloud"),
    ):
        shutil.copyfile(
            output.parent / f"recording/screenshots/{source_name}.png",
            output / f"figures/demo-{figure_name}.png",
        )
    fonts = output / "fonts"
    fonts.mkdir(exist_ok=True)
    for family in ("serif", "sans", "mono"):
        directory = Path(f"/usr/share/fonts/liberation-{family}-fonts")
        for path in directory.glob("*.ttf"):
            shutil.copyfile(path, fonts / path.name)
    license_path = Path("/usr/share/licenses/liberation-serif-fonts/LICENSE")
    if license_path.exists():
        shutil.copyfile(license_path, fonts / "LICENSE")
    for name in ("TZ.md", "FINAL_REVIEW.md", "FINAL_3D_REVIEW.md", "GEOMETRY_REVIEW.md"):
        shutil.copyfile(Path("docs") / name, output / name)
    source = Path("docs/MATH_REPORT.md").read_text().split("\n", 1)[1]
    source = re.sub(
        r"Робоча редакція від .*?Позначення",
        "Редакція від 19.12.2026. Позначення",
        source,
        count=1,
        flags=re.S,
    )
    source = INTRO + source + OUTRO + Path("outputs/report-evidence/layers.md").read_text()
    for old, new in (
        ("../scripts/", "../code/scripts/"),
        ("../src/", "../code/src/"),
        ("../configs/", "../code/configs/"),
        ("../outputs/report-evidence/", "evidence/"),
        ("../outputs/final-scene-review/", "../results/final-scene-review/"),
    ):
        source = source.replace(old, new)
    (output / "source.md").write_text(source)
    body = pypandoc.convert_text(
        source,
        to="typst",
        format="markdown+tex_math_single_backslash+pipe_tables",
        extra_args=["--wrap=none", "--shift-heading-level-by=-1"],
    )
    (output / "body.typ").write_text(body)
    (output / "report.typ").write_text(TEMPLATE)
    metadata = {
        "author": args.author,
        "group": args.group,
        "teacher": args.teacher,
        "title": "Доповнення глибини та побудова 3D-сцени за даними LiDAR і камери",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    subprocess.run(
        [
            "typst",
            "compile",
            "--ignore-system-fonts",
            "--font-path",
            str(fonts),
            "--root",
            str(output.parent),
            str(output / "report.typ"),
            str(output / "report.pdf"),
        ],
        check=True,
    )
    print("Compiled report:", output / "report.pdf")


if __name__ == "__main__":
    main()
