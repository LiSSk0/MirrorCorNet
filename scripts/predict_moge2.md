# Получение глубины MoGe-2 Small

Окружение с PyTorch находится на диске D: `D:\Datasets\envs\MirrorCorNet`.
Для запуска используется Python именно из этой папки. Старую `.venv` в проекте не меняем.

## Запуск в PowerShell

```powershell
cd "C:\Users\asus\Desktop\Python Projects\MirrorCorNet"
& "D:\Datasets\envs\MirrorCorNet\Scripts\python.exe" scripts\predict_moge2.py
```

В PyCharm можно выбрать этот же файл `python.exe` как интерпретатор проекта.

## Как работает

1. Читает список RGB из `D:/Datasets/prepared/mirror3d_nyu/manifest.json`.
2. Загружает MoGe-2 Small с локальными весами `D:/Datasets/weights/moge2/model.pt`.
3. Превращает фотографию в три канала RGB со значениями 0–1 и запускает модель.
4. Сохраняет глубину в метрах в том же размере, что и RGB (608x456).

Эталонная глубина и маски зеркал в модель не передаются. Веса не обучаются.
Масштаб не подгоняется под эталон.
`NUM_TOKENS = 1200` - начальная настройка детализации, рекомендуемый диапазон 1200-2500:
   - 1200 — быстрее, меньше расход памяти.
   - 1800 — промежуточный вариант.
   - 2500 — обычно больше деталей, но медленнее и требует больше памяти.
Вычисления выполняются в float32. Сейчас установлена CPU-версия PyTorch;
расчёт идёт на процессоре. Прогресс выводится после каждого изображения.

## Результат

Все новые результаты сохраняются внутри `D:/Datasets/prepared/mirror3d_nyu`:

- `moge_depth/*.npy` — глубина в метрах, float32; это будущий вход CNN.
- `moge_valid_mask/*.png` — где глубина конечная и положительная; невалидные значения в NPY заменены на 0.
- `moge_model_mask/*.png` — дополнительная маска достоверности, предсказанная самой MoGe. Это не маска зеркал. Глубина за её пределами сохраняется; использовать её для скрытого исключения сложных зеркальных пикселей при оценке нельзя.
- `moge_intrinsics/*.npy` — нормализованная матрица камеры, 3x3, для последующего построения облака точек. Для перевода в пиксельные координаты первую строку умножают на ширину RGB, вторую — на высоту.
- `moge_previews/samples.png` — RGB и глубина для первых пяти кадров. Яркость нормализована только в превью, файлы NPY остаются в метрах.
- `moge_manifest.json`, `moge_report.json` — список файлов и параметры запуска. Отчёт со статусом `complete` появляется после обработки всех кадров.

Исходные файлы и RefinedDepth не меняются. При наличии результатов скрипт остановится,
чтобы их не перезаписать. После прерывания сохраните частичные результаты отдельно
перед повторным запуском. Пути и настройки находятся в константах в начале скрипта.

## Повторная установка окружения при необходимости

Эти команды нужны только на новом окружении, не перед каждым запуском.
Временные файлы и кэш загрузок тоже направлены на D:.

```powershell
$env:TEMP = "D:\Datasets\envs\_tmp"
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = "D:\Datasets\envs\_pip_cache"
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
py -3.12 -m venv "D:\Datasets\envs\MirrorCorNet"
& "D:\Datasets\envs\MirrorCorNet\Scripts\python.exe" -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
& "D:\Datasets\envs\MirrorCorNet\Scripts\python.exe" -m pip install -r scripts\requirements_moge2.txt
& "D:\Datasets\envs\MirrorCorNet\Scripts\python.exe" -m pip install --no-deps "https://github.com/microsoft/MoGe/archive/925b8ed835a7a9cdb7578ba15c658a0afc969030.zip" "https://github.com/EasternJournalist/utils3d/archive/3fab839f0be9931dac7c8488eb0e1600c236e183.zip"
```

Устанавливаются только зависимости нашего Python-инференса. Опциональные веб-интерфейс,
рендеринг и экспорт официальной программы MoGe здесь не используются.

Источники: [MoGe-2 Python API](https://github.com/microsoft/MoGe/blob/925b8ed835a7a9cdb7578ba15c658a0afc969030/moge/model/v2.py),
[PyTorch 2.7.1](https://pytorch.org/get-started/previous-versions/#v271).
