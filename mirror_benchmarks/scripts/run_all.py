"""Последовательный запуск моделей в отдельных процессах"""

from pathlib import Path
import subprocess
import sys
import tomllib


MODELS_TO_RUN = [
    "efficientnet_lite",
    "mobilenetv3",
    "efficientnet_medium",
    "efficientnet_pruned",
]

# настройки одинаковые для всех моделей
DEVICE = "cpu"  # устройство вычислений (cpu или cuda)
CPU_THREADS = 4  # число вычислительных потоков PyTorch на процессоре
INPUT_SIZE = (416, 416)  # размер входного изображения: ширина, высота
THRESHOLD = 0.5  # пиксель считается зеркалом при вероятности >= 0.5
WARMUP = 3  # число прогревочных запусков до начала замеров
REPEATS = 5  # число проходов по выборке для замера скорости
SPLIT = "val"  # часть датасета для сравнения моделей: валидационная
SPLIT_SEED = 42  # фиксирует случайное разделение сцен для повторяемости
VAL_FRACTION = 0.15  # доля сцен для валидации: 15%
TEST_FRACTION = 0.15  # доля сцен для итогового тестирования: 15%
# т.е. имеем 70% - train, 15% - val, 15% - test

with open("mirror_benchmarks/config.toml", "rb") as stream:
    configuration = tomllib.load(stream)
RESULTS_DIR = Path(configuration["paths"]["results_dir"])
DATA_DIR = Path(configuration["paths"]["data_dir"])
WEIGHTS_DIR = Path(configuration["paths"]["weights_dir"])
MODELS = {name: WEIGHTS_DIR / path for name, path in configuration["models"].items()}


def main():
    # каждая модель получает новый процес, её память не смешивается с предыдущей,
    # чтобы замеры были в одинаковых условиях
    benchmark = "mirror_benchmarks/scripts/benchmark.py"
    failures = []
    for model in MODELS_TO_RUN:
        if model not in MODELS:
            raise ValueError(f"Модель не указана в config.toml: {model}")
        print(f"\nЗапускаем {model}", flush=True)
        completed = subprocess.run([sys.executable, "-B", str(benchmark), model])
        if completed.returncode:
            failures.append(model)
    if failures:
        raise SystemExit("Не завершились: " + ", ".join(failures))


if __name__ == "__main__":
    main()
