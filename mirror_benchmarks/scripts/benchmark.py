"""Измерение качества, скорости и памяти моделей сегментации зеркал."""

import csv
from datetime import datetime
import hashlib
import importlib
import json
import platform
import random
import sys
import threading
from time import perf_counter
import traceback

import numpy as np
from PIL import Image, ImageDraw
import psutil
import torch
import torch.nn.functional as F
import torchvision
import timm

import run_all as cfg

MIB = 1024 ** 2

FIELDS = ['model', 'run_id', 'status', 'split', 'protocol_id',
          'image_count', 'scene_count', 'parameters_m', 'weights_mb',
          'mean_iou', 'global_iou', 'mean_forward_ms', 'mean_photo_ms',
          'p95_photo_ms', 'peak_ram_mib', 'inference_peak_ram_mib',
          'peak_vram_mib', 'device', 'error']


def select_samples():
    # Фиксированное разделение по сценам, а не случайным соседним кадрам.
    manifest_path = cfg.DATA_DIR / "manifest.json"
    raw = manifest_path.read_bytes()
    samples = json.loads(raw)
    scenes = sorted({sample["scene_id"] for sample in samples})
    random.Random(cfg.SPLIT_SEED).shuffle(scenes)
    n_val = max(1, round(len(scenes) * cfg.VAL_FRACTION))
    n_test = max(1, round(len(scenes) * cfg.TEST_FRACTION))
    if n_val + n_test >= len(scenes):
        raise ValueError("Недостаточно сцен для train/val/test.")
    groups = {"val": scenes[:n_val], "test": scenes[n_val:n_val + n_test],
              "train": scenes[n_val + n_test:]}
    split = {"seed": cfg.SPLIT_SEED, "manifest_sha256": hashlib.sha256(raw).hexdigest(),
             "scenes": groups,
             "sample_ids": {name: [s["sample_id"] for s in samples if s["scene_id"] in group]
                            for name, group in groups.items()}}
    selected = [s for s in samples if s["scene_id"] in groups[cfg.SPLIT]]
    if not selected:
        raise ValueError("Выбранная выборка пуста.")
    return selected, split


def read_input(sample):
    # Декодируем RGB, меняем размер и выполняем нормализацию авторов.
    with Image.open(cfg.DATA_DIR / sample["rgb"]) as image:
        image = image.convert("RGB")
        rgb = np.array(image)
        small = np.array(image.resize(cfg.INPUT_SIZE, Image.Resampling.BILINEAR))
    tensor = torch.from_numpy(small).permute(2, 0, 1).float() / 255
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return rgb, ((tensor - mean) / std).unsqueeze(0).to(cfg.DEVICE)


def restore_mask(final, shape):
    # Возвращаем вероятность к размеру RGB и только затем применяем порог.
    probability = F.interpolate(final, size=shape, mode="bilinear", align_corners=False)
    probability = probability[0, 0].float().cpu().numpy()
    if not np.isfinite(probability).all():
        raise ValueError("Модель вернула NaN или бесконечность.")
    return probability >= cfg.THRESHOLD


def mask_scores(predicted, truth):
    # IoU — доля пересечения двух масок относительно их объединения.
    if predicted.shape != truth.shape:
        raise ValueError("Размеры предсказанной и эталонной масок различаются.")
    intersection = int(np.count_nonzero(predicted & truth))
    union = int(np.count_nonzero(predicted | truth))
    return (intersection / union if union else 1.0), intersection, union


class PeakRAM:
    def __init__(self):
        # Общий пик включает загрузку весов; второй пик относится к измерениям.
        self.process = psutil.Process()
        self.peak = 0
        self.inference_peak = 0
        self.measuring = False
        self.finished = threading.Event()
        self.thread = threading.Thread(target=self.monitor, daemon=True)

    def sample(self):
        # RSS — физическая оперативная память процесса в данный момент.
        info = self.process.memory_info()
        self.peak = max(self.peak, info.rss, getattr(info, "peak_wset", 0))
        if self.measuring:
            self.inference_peak = max(self.inference_peak, info.rss)

    def monitor(self):
        # Опрос каждые 10 мс; очень короткие всплески могут быть пропущены.
        while not self.finished.wait(0.01):
            self.sample()

    def start(self):
        self.sample()
        self.thread.start()

    def stop(self):
        self.finished.set()
        self.thread.join()
        self.sample()


def load_model(name):
    # Pruned использует прежние размеры слоёв; применяем её сохранённые маски.
    architecture = "efficientnet_medium" if name == "efficientnet_pruned" else name
    module = importlib.import_module(f"models.{architecture}")
    model = module.PMDLite()
    state = torch.load(cfg.MODELS[name], map_location="cpu", weights_only=True)
    if name == "efficientnet_pruned":
        effective = {}
        for key in model.state_dict():
            layer, parameter = key.rsplit(".", 1)
            wrapped = f"{layer}.module.{parameter}"
            if wrapped in state:
                value = state[wrapped]
                if key + "_mask" in state:
                    value = value * state[key + "_mask"]
                effective[key] = value
            else:
                effective[key] = state[key]
        state = effective
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def collect():
    # Все запуски сохраняются; разные протоколы помечаются разными protocol_id.
    rows = [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(cfg.RESULTS_DIR.glob("*/*/summary.json"))]
    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (cfg.RESULTS_DIR / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Таблица: {cfg.RESULTS_DIR / 'summary.csv'}")


def write_json(path, value):
    # Записываем читаемый отчёт о запуске.
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def synchronize():
    # CUDA считает асинхронно: перед чтением таймера нужно дождаться окончания.
    if cfg.DEVICE.startswith("cuda"):
        torch.cuda.synchronize()


def save_preview(rows, output):
    # Фото, предсказание поверх него и правильная маска для первых пяти кадров.
    sheet = Image.new("RGB", (912, 254 * len(rows)), "white")
    for i, (rgb, predicted, truth, label) in enumerate(rows):
        overlay = rgb.astype(np.float32).copy()
        overlay[predicted] = 0.55 * overlay[predicted] + 0.45 * np.array([255, 0, 0])
        panels = (Image.fromarray(rgb), Image.fromarray(overlay.astype(np.uint8)),
                  Image.fromarray(truth.astype(np.uint8) * 255).convert("RGB"))
        for column, panel in enumerate(panels):
            sheet.paste(panel.resize((304, 228)), (304 * column, 254 * i + 26))
        ImageDraw.Draw(sheet).text((8, 254 * i + 6),
                                   f"{label} | RGB                         Prediction                         Ground truth",
                                   fill="black")
    sheet.save(output)


@torch.inference_mode()
def run(name):
    # Каждая модель измеряется в отдельном процессе.
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = cfg.RESULTS_DIR / name / run_id
    output.mkdir(parents=True, exist_ok=False)
    report = {"model": name, "run_id": run_id, "status": "running", "split": cfg.SPLIT,
              "device": cfg.DEVICE, "image_count": 0}
    ram = PeakRAM()
    ram.start()
    try:
        if cfg.REPEATS < 1 or cfg.WARMUP < 1:
            raise ValueError("REPEATS и WARMUP должны быть положительными.")
        torch.set_num_threads(cfg.CPU_THREADS)
        torch.set_num_interop_threads(1)
        samples, splits = select_samples()
        write_json(output / "dataset_split.json", splits)
        # Хеши входов не входят в таймер и позволяют заметить изменившиеся данные.
        input_hashes = []
        for sample in samples:
            for field in ("rgb", "gt_mirror_mask"):
                path = cfg.DATA_DIR / sample[field]
                input_hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        protocol = {"version": 1, "manifest": splits["manifest_sha256"], "split": cfg.SPLIT,
                    "seed": cfg.SPLIT_SEED, "ids": [s["sample_id"] for s in samples],
                    "input_hashes": input_hashes, "input_size": cfg.INPUT_SIZE,
                    "threshold": cfg.THRESHOLD, "warmup": cfg.WARMUP, "repeats": cfg.REPEATS,
                    "threads": cfg.CPU_THREADS, "device": cfg.DEVICE, "precision": "float32",
                    "crf": False, "resize": "PIL bilinear input, torch bilinear output; no letterbox",
                    "torch": str(torch.__version__), "timm": timm.__version__,
                    "torchvision": torchvision.__version__, "cpu": platform.processor(),
                    "platform": platform.platform()}
        report["protocol_id"] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:12]
        write_json(output / "protocol.json", protocol)
        with cfg.MODELS[name].open("rb") as stream:
            report["weights_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        report["weights_mb"] = cfg.MODELS[name].stat().st_size / 1e6
        model = load_model(name).to(cfg.DEVICE)
        report["parameters_m"] = sum(p.numel() for p in model.parameters()) / 1e6
        report["scene_count"] = len({s["scene_id"] for s in samples})
        report["versions"] = {"python": sys.version, "torch": str(torch.__version__),
                              "torchvision": torchvision.__version__, "timm": timm.__version__,
                              "psutil": psutil.__version__}
        print(f"{name}: {len(samples)} фото, {cfg.DEVICE}, {report['parameters_m']:.2f} млн параметров", flush=True)

        _, warmup = read_input(samples[0])
        for _ in range(cfg.WARMUP):
            result = model(warmup)
            del result
        synchronize()
        del warmup
        if cfg.DEVICE.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
            report["gpu"] = torch.cuda.get_device_name()
        ram.measuring = True

        (output / "masks").mkdir()
        previews, first_scores, photo_times, forward_times = [], {}, [], []
        columns = ["sample_id", "scene_id", "repeat", "iou", "intersection", "union", "forward_ms", "photo_ms"]
        with (output / "per_image.csv").open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for repeat in range(1, cfg.REPEATS + 1):
                for position, sample in enumerate(samples, 1):
                    synchronize()
                    start_photo = perf_counter()
                    rgb, tensor = read_input(sample)
                    synchronize()
                    start_forward = perf_counter()
                    outputs = model(tensor)
                    final = outputs[-1]  # Sigmoid уже применён авторами модели.
                    synchronize()
                    forward_ms = (perf_counter() - start_forward) * 1000
                    predicted = restore_mask(final, rgb.shape[:2])
                    synchronize()
                    photo_ms = (perf_counter() - start_photo) * 1000
                    del tensor, outputs, final
                    # Чтение эталона, IoU, CSV и PNG выполняются вне таймеров.
                    with Image.open(cfg.DATA_DIR / sample["gt_mirror_mask"]) as image:
                        truth = np.array(image) > 0
                    iou, intersection, union = mask_scores(predicted, truth)
                    writer.writerow(dict(sample_id=sample["sample_id"], scene_id=sample["scene_id"],
                                         repeat=repeat, iou=iou, intersection=intersection, union=union,
                                         forward_ms=forward_ms, photo_ms=photo_ms))
                    stream.flush()
                    forward_times.append(forward_ms)
                    photo_times.append(photo_ms)
                    if repeat == 1:
                        first_scores[sample["sample_id"]] = (iou, intersection, union)
                        Image.fromarray(predicted.astype(np.uint8) * 255).save(
                            output / "masks" / f"{sample['sample_id']}.png")
                        if position <= 5:
                            previews.append((rgb, predicted, truth, sample["sample_id"]))
                    print(
                        f"{repeat}/{cfg.REPEATS}, {position}/{len(samples)}: {sample['sample_id']}, IoU={iou:.3f}, {photo_ms:.0f} мс",
                        flush=True)
        ram.measuring = False
        ram.sample()
        scores = list(first_scores.values())
        total_union = sum(s[2] for s in scores)
        report.update(status="complete", image_count=len(scores), measurements=len(photo_times),
                      mean_iou=float(np.mean([s[0] for s in scores])),
                      global_iou=sum(s[1] for s in scores) / total_union if total_union else 1.0,
                      mean_forward_ms=float(np.mean(forward_times)), mean_photo_ms=float(np.mean(photo_times)),
                      p95_photo_ms=float(np.percentile(photo_times, 95)),
                      peak_vram_mib=torch.cuda.max_memory_allocated() / MIB if cfg.DEVICE.startswith("cuda") else None)
        save_preview(previews, output / "previews.png")
    except BaseException as error:
        report.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        (output / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        ram.stop()
        report.update(peak_ram_mib=ram.peak / MIB, inference_peak_ram_mib=ram.inference_peak / MIB)
        write_json(output / "summary.json", report)
        collect()
    print(f"Результаты: {output}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in cfg.MODELS:
        raise SystemExit("Ожидается имя модели из config.toml. Точка входа: scripts/run_all.py.")
    run(sys.argv[1])
