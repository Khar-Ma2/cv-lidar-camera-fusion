"""Package the completed report, source, demonstration inputs and actual recording."""

import argparse
import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

INSTRUCTIONS = r"""# Комплект залікового проєкту

Автор: Khar-Ma2.


## Що відкрити

- `report/report.pdf` — докладний звіт; Typst-вихідники поруч.
- `demonstration.mp4` — реальний запис програми, без озвучення (MP4/H.264).
- `code/` — вихідний код, конфігурації, notebook та зафіксовані залежності.
- `data/` — три справжні кадри KITTI, RGB, sparse depth, target та K у NPZ.
- `weights/` — фінальні M0/M1 best checkpoint з перевіреними SHA-256.
- `results/` — числові докази оцінювання, перевірки геометрії та 3D-експорти.
- `demo-output/` — результати саме того запуску, що показаний у відео.
- `recording/` — запис вікна термінала, журнал inference та опис сегментів відео.

## Запуск програми

Перевірене середовище: Linux x86_64, Python 3.13, CPU PyTorch; GPU не потрібна.
Встановити mise: https://mise.jdx.dev/getting-started.html.
Mise вибирає Python та uv із конфігурації проєкту.
У терміналі перейти до розпакованого комплекту:

```bash
cd code
mise trust
mise run sync
mise run demo -- --bundle ..
```

Команда обробляє три кадри обома моделями, друкує перебіг і записує результати
у `demo-output/latest/`. `--output` задає інший каталог. Відкрити `panel.png`
звичайним переглядачем зображень; `views.png` показує геометричні види,
`cloud.ply` можна відкрити переглядачем PLY. Власного UI та сервера немає.
Початкове встановлення залежностей потребує мережі; подальший запуск
працює з локальними даними й вагами, без авторизації, Colab та GPU.
Навчання не запускається. Демонстрація має статус попереднього 3D-перегляду.

Прапори програми передаються після `--`:

| Прапор | Типове значення | Вплив |
|---|---|---|
| `--bundle PATH` | `outputs/submission` | Дані й ваги з перевіркою SHA-256 |
| `--output PATH` | `<bundle>/demo-output/latest` | Куди записати PNG/NPY/PLY/JSON |
| `-h`, `--help` | — | Довідка без inference; також `mise run demo-help` |

З кореня репозиторію достатньо `mise run demo`. У розпакованому комплекті,
з каталогу `code/`, потрібно задати `--bundle ..`.
Шляхи відлічуються від каталогу `mise.toml`. Вихідний каталог не впливає на прогноз.
Три кадри та пара моделей зафіксовані; CUDA обирається автоматично, інакше CPU
з двома потоками. Припинити запуск можна Ctrl+C; потім повторити для повного експорту.

```bash
mise run demo -- --bundle .. --output ../demo-output/my-run
mise run demo-help
mise run --dry-run demo -- --bundle ..
mise run cli -- --help
mise run cli -- infer --help
```

`--dry-run` перед назвою задачі — прапор mise: лише показує команду.
`cli` керує підготовкою даних, оцінюванням, infer та viz; навчання лише на GPU-VPS.
Для перевірки математичних виведень, з каталогу `code/`:

```bash
mise run report-math
```

Остання команда перевіряє формули без навчання й записує
`code/outputs/report-evidence/math-checks.json`; первісні перевірки є у
`report/evidence/math-checks.json`. Результати нових запусків не змінюють
відео чи зафіксовані метрики. Для збереження stdout можна використати `tee`.

## Відтворення PDF та відео

З кореня комплекту, за встановленого Typst 0.14.2:

```bash
typst compile --ignore-system-fonts --font-path report/fonts --root . \
  report/report.typ report/report.pdf
```

Це рендерить нативний Typst без Pandoc. Вихідний Markdown є в `report/source.md`.
Для зміни Markdown і повторної конвертації потрібні матеріали `report/authoring/`,
`code/scripts/build_typst_report.py` і pypandoc_binary з `requirements-submission.txt`.
Інструкція відтворення авторського середовища — `report/authoring/README.md`.

Відео містить захоплення справжнього вікна термінала під час запуску програми,
після чого показує PNG, збережені цим самим запуском. Журнал, команда та перелік
вихідних зображень є у `recording/recording.json` і `recording/inference.log`.
Для нового запису можна використати звичайний засіб запису екрана; додаткова
бібліотека для відео не потрібна для роботи програми.


Прапори окремого `mise run cli -- infer`:

| Прапор | Типове значення | Вплив |
|---|---|---|
| `--ckpt PATH` | Обов'язковий | Checkpoint моделі; визначає ваги й M0/M1 |
| `--manifest PATH` | Шлях із checkpoint | Дані та K; SHA-256 має збігатися з навчальним manifest |
| `--split fit/dev/test` | `test` | Піднабір, у якому шукається кадр |
| `--frame INDEX_OR_ID` | `0` | Індекс із нуля всередині split або повний ID |
| `--output PATH` | Обов'язковий | Каталог PNG/NPY/PLY та scene.json |
| `--calibration-review PATH` | Не задано | Зовнішній запис уже прийнятої перевірки калібрування |

Звичайний `infer` перевіряє всі файли manifest та вимагає підтвердженого калібрування.
Це режим для повного підготовленого набору. Для трьох комплектних кадрів слід
використовувати `demo`, де 3D позначено як попередній перегляд.
`viz --run PATH` повторно будує види з `cloud.ply`; додатковий `--interactive`
відкриває стандартний Open3D-переглядач за встановленого `mise run sync-viewer`.

## Межі демонстрації та висновку

Три комплектні кадри належать до fit і показують роботу програми, а не незалежний
тест. Оригінальний manifest містить 5000 fit / 203 dev / 251 test записів,
але тут матеріалізовані лише три NPZ. Це не повний навчальний набір.
Його отримання описане у конфігураціях джерел і notebook; S3 не вбудовано в
навчальний цикл. Фінальні test-метрики вже обчислено на всіх 251 test-кадрах.
Архів оцінювання містить metrics.json та точні вхідні маски для аудиту.

На test MAE: M0 0.254265 м, M1 0.254732 м; B2 0.342415 м.
Перевага RGB мала; один seed і один test-заїзд не доводять статистичної стійкості.
Прогноз поза еталонними вимірами може утворювати хибні поверхні.
«Спільна область еталона» — діагностичний режим із GT-маскою, а не спосіб
очищення майбутнього сканування. Формальне ручне приймання SC-K не заявляється.

## Походження й контроль файлів

`data/LICENSE.md` містить авторство KITTI та CC BY-NC-SA 3.0;
`weights/NOTICE.md` — походження та ліцензію ваг. Незалежна MIT/Apache-ліцензія
до датасету або ваг не застосовується. Код не містить секретів доступу.
`SHA256SUMS` охоплює всі комплектні файли, окрім самого списку.
Перевірка в Linux: `sha256sum --check SHA256SUMS` з кореня комплекту.
Абсолютні шляхи у старих audit JSON — історичне походження, для демо не потрібні.
"""

KITTI_NOTICE = """# KITTI: походження демонстраційних даних

Copyright: Andreas Geiger, Philip Lenz, Christoph Stiller, Raquel Urtasun
та автори KITTI Vision Benchmark Suite.
Джерело й умови: https://www.cvlibs.net/datasets/kitti/.
Ліцензія: Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported.
Повний текст: https://creativecommons.org/licenses/by-nc-sa/3.0/legalcode.
Дані та їхні перетворення надаються за цією самою ліцензією; комерційне
використання не дозволене. Зберігайте авторство та цю примітку при поширенні.

Geiger A., Lenz P., Urtasun R. Are we ready for Autonomous Driving?
The KITTI Vision Benchmark Suite. CVPR, 2012.
Geiger A., Lenz P., Stiller C., Urtasun R. Vision meets Robotics:
The KITTI Dataset. IJRR, 2013.

Використано KITTI Depth Completion (еталон і projected raw LiDAR) та KITTI Raw
(RGB, калібрування). Три кадри image_02 поїздки 2011_09_26_drive_0009_sync:
0000000005, 0000000225, 0000000441. RGB і depth обрізані знизу по центру до
352×1216; K скоригована під crop. Глибини декодовані у метри float32,
недійсні значення позначені нулями. NPZ також містить target та матрицю K.
PNG-візуалізації глибини використовують колірну шкалу, а не RGB-значення сенсора.
Оригінальні файли калібрування й три raw RGB/Velodyne приклади є у `raw/`.
Точне походження архівів — `../results/final-scene-review/*/source.json`.
URL джерел винесено у `../code/configs/kitti-large-source.toml`.
`manifest.json` є незміненим повним записом експерименту; лише три його файли
входять до цього комплекту. Вибір демонстрації та SHA-256 — у `demo.json`.
"""


def copy_artifact(source, destination):
    destination = Path(destination)
    if destination.exists():
        destination.chmod(destination.stat().st_mode | 0o200)
    return shutil.copyfile(source, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("outputs/submission"))
    parser.add_argument("--archive", type=Path, default=Path("outputs/fusion3d-submission.zip"))
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    code = bundle / "code"
    if code.exists():
        shutil.rmtree(code)
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], text=True
    ).split("\0")
    for name in filter(None, files):
        source = Path(name)
        if source.is_file():
            destination = code / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
    results = bundle / "results"
    shutil.copytree(
        "outputs/final-scene-review",
        results / "final-scene-review",
        dirs_exist_ok=True,
        copy_function=copy_artifact,
    )
    audit = json.loads((bundle / "report/evidence/checkpoint-audit.json").read_text())
    test = json.loads((bundle / "report/evidence/test-checks.json").read_text())
    for label, snapshot, remote in (
        ("dev", audit["snapshot"], "evaluations/kitti-large-finetune-dev"),
        ("test", test["snapshot"], "evaluations/kitti-large-finetune-test"),
    ):
        shutil.copytree(
            Path(snapshot) / remote,
            results / label,
            dirs_exist_ok=True,
            copy_function=copy_artifact,
        )
    shutil.copytree(
        "data/kitti-final-scene-raw",
        bundle / "data/raw",
        dirs_exist_ok=True,
        copy_function=copy_artifact,
    )
    (bundle / "README.md").write_text(INSTRUCTIONS)
    (bundle / "data/LICENSE.md").write_text(KITTI_NOTICE)
    (bundle / "weights/NOTICE.md").write_text(
        "# Фінальні ваги M0/M1\n\n"
        "Автор проєкту: Khar-Ma2.\n"
        "Навчання виконано у цьому проєкті на KITTI.\n"
        "Ліцензія опублікованої моделі: CC BY-NC-SA 3.0.\n"
        "https://creativecommons.org/licenses/by-nc-sa/3.0/legalcode\n\n"
        "Джерело: https://huggingface.co/kharma1/cv-lidar-camera-fusion/tree/"
        "9394f2702d5fd6046d3219954e457fe0457cec68/runs/kitti-large-finetune\n"
        "Файли best.pt відповідають епосі 10. SHA-256 містяться у data/demo.json.\n"
        "Походження KITTI та авторство: ../data/LICENSE.md.\n"
    )
    authoring = bundle / "report/authoring"
    for name in (
        "MATH_REPORT.md",
        "TZ.md",
        "FINAL_REVIEW.md",
        "FINAL_3D_REVIEW.md",
        "GEOMETRY_REVIEW.md",
    ):
        authoring.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path("docs") / name, authoring / name)
    (authoring / "README.md").write_text(
        "# Повторна конвертація Markdown\n\n"
        "Нативний report.typ компілюється самостійно; ці матеріали потрібні лише "
        "для повторного складання body.typ із Markdown.\n\n"
        "У каталозі code/ створити docs/, скопіювати сюди *.md з цього каталогу, "
        "а report/figures скопіювати у docs/figures. "
        "Скопіювати report/evidence у code/outputs/report-evidence. "
        "Запустити build_typst_report.py --output ../report з аргументами "
        "--author, --group, --teacher як у report/metadata.json. "
        "Потрібен pypandoc_binary, Typst та шрифти Liberation. "
        "Готові файли шрифтів є у report/fonts.\n"
    )
    raw_recording = bundle / "recording/raw"
    if raw_recording.exists():
        shutil.rmtree(raw_recording)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (bundle / "source-version.json").write_text(
        json.dumps(
            {
                "revision": revision,
                "repository": "https://github.com/Khar-Ma2/cv-lidar-camera-fusion",
                "working_tree_status": subprocess.check_output(
                    ["git", "status", "--short"], text=True
                ),
            },
            indent=2,
        )
    )
    checksums = []
    for path in sorted(bundle.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            checksums.append(f"{digest}  {path.relative_to(bundle).as_posix()}")
    (bundle / "SHA256SUMS").write_text("\n".join(checksums) + "\n")
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        args.archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as zip:
        for path in sorted(bundle.rglob("*")):
            if path.is_file():
                zip.write(path, Path("fusion3d-submission") / path.relative_to(bundle))
    with zipfile.ZipFile(args.archive) as zip:
        assert zip.testzip() is None
    print(f"Packaged {len(checksums)} files: {args.archive}")


if __name__ == "__main__":
    main()
