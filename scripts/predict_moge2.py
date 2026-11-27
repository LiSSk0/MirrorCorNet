"""Получает глубину MoGe-2 Small для подготовленных RGB-изображений."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import torch
from moge.model.v2 import MoGeModel


DATA_DIR = Path("D:/Datasets/prepared/mirror3d_nyu")
WEIGHTS_PATH = Path("D:/Datasets/weights/moge2/model.pt")
DEPTH_DIR = DATA_DIR / "moge_depth"
VALID_DIR = DATA_DIR / "moge_valid_mask"
MODEL_MASK_DIR = DATA_DIR / "moge_model_mask"
CAMERA_DIR = DATA_DIR / "moge_intrinsics"
PREVIEW_DIR = DATA_DIR / "moge_previews"

NUM_TOKENS = 1200  # начальная настройка скорости/детализации для Small
CPU_THREADS = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MOGE_REVISION = "925b8ed835a7a9cdb7578ba15c658a0afc969030"  # хэш коммита git, чтобы знать точную использованную версию


def save_prediction(sample_id, prediction):
    # сохраняем глубину в метрах, маски достоверности и параметры камеры
    depth = prediction["depth"].float().cpu().numpy()
    valid = np.isfinite(depth) & (depth > 0)  # отмечаем пиксели, где глубина >0 и не содержит NaN/бесконечность
    model_mask = prediction["mask"].cpu().numpy().astype(bool) & valid  # исключаем из маски невалидные пиксели
    depth = np.where(valid, depth, 0).astype(np.float32)  # заменяем невалидную глубину на 0
    intrinsics = prediction["intrinsics"].float().cpu().numpy()  # получаем параметры камеры

    # сохраняем глубину и параметры камеры в .npy, маски в .png:
    # белый пиксель означает Валидный, чёрный Невалидный
    np.save(DEPTH_DIR / f"{sample_id}.npy", depth, allow_pickle=False)
    np.save(CAMERA_DIR / f"{sample_id}.npy", intrinsics, allow_pickle=False)
    Image.fromarray(valid.astype(np.uint8) * 255).save(VALID_DIR / f"{sample_id}.png")
    Image.fromarray(model_mask.astype(np.uint8) * 255).save(MODEL_MASK_DIR / f"{sample_id}.png")
    return depth, valid


def preview_row(rgb, depth, valid, sample_id):
    # формируем строку превью - слева фото, справа глубина
    # выбираем границы яркости, переводим глубину в яркость от 0 до 255 (только для превью)
    gray = np.zeros(depth.shape, dtype=np.uint8)
    if valid.any():
        low, high = np.percentile(depth[valid], [2, 98])
        gray[valid] = (np.clip((depth[valid] - low) / max(float(high - low), 1e-6), 0, 1) * 255).astype(np.uint8)
    row = Image.new("RGB", (608, 254), "white")
    row.paste(Image.fromarray(rgb).resize((304, 228)), (0, 26))
    row.paste(Image.fromarray(gray).convert("RGB").resize((304, 228)), (304, 26))
    ImageDraw.Draw(row).text((8, 6), f"{sample_id} | RGB                                              MoGe-2 depth", fill="black")
    return row


@torch.inference_mode()
def predict():
    # загружаем готовую модель (веса), обрабатываем все фотки RGB из манифеста и пишем отчёт
    samples = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    weights = WEIGHTS_PATH.resolve(strict=True)  # используем уже скачанные веса
    folders = (DEPTH_DIR, VALID_DIR, MODEL_MASK_DIR, CAMERA_DIR, PREVIEW_DIR)
    if any(path.is_file() for folder in folders for path in folder.rglob("*")) or any(
        (DATA_DIR / name).exists() for name in ("moge_manifest.json", "moge_report.json")
    ):
        raise FileExistsError("Результаты MoGe-2 уже существуют, перезаписывать их не будем.")

    torch.set_num_threads(CPU_THREADS)
    model = MoGeModel.from_pretrained(str(weights)).to(DEVICE).eval()  # создаем модель MoGe2
    model.enable_pytorch_native_sdpa()  # настройка pytorch для эффективности
    print(f"MoGe-2 Small; устройство: {DEVICE}; изображений: {len(samples)}", flush=True)
    for folder in folders:  # создаём все пути если нет
        folder.mkdir(parents=True, exist_ok=True)

    records, previews = [], []
    for position, sample in enumerate(samples, 1):
        sample_id = sample["sample_id"]
        with Image.open(DATA_DIR / sample["rgb"]) as image:
            rgb = np.array(image.convert("RGB"))
        # переводим фото в формат, понятный модели:
        #   массив NumPy в тензор PyTorch;
        #   меняем порядок измерений: высота * ширина * RGB -> RGB * высота * ширина;
        #   переводим числа в float;
        #   переводим яркость пикселей из диапазона 0-255 в 0-1;
        #   помещаем тензор на выбранный DEVICE.
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(DEVICE)

        start_time = perf_counter()
        # по маске модели глубину не обнуляем, тк внутри зеркал тоже нужны предсказания;
        # use_fp16=False - используем обычную точность вычислений float32;
        prediction = model.infer(tensor, num_tokens=NUM_TOKENS, apply_mask=False, use_fp16=False)
        # убеждаемся что высота и ширина карты глубины совпадают с фотографией. иначе ошибка
        assert tuple(prediction["depth"].shape) == rgb.shape[:2]
        # сохраняем резы и получаем два массива - глубину и маску пикселей с допустимой глубиной
        depth, valid = save_prediction(sample_id, prediction)
        elapsed_time = perf_counter() - start_time

        records.append({
            "sample_id": sample_id, "rgb": sample["rgb"],
            "depth": f"moge_depth/{sample_id}.npy",
            "valid_mask": f"moge_valid_mask/{sample_id}.png",
            "model_mask": f"moge_model_mask/{sample_id}.png",
            "intrinsics": f"moge_intrinsics/{sample_id}.npy",
            "invalid_depth_pixels": int(np.count_nonzero(~valid)),
            "seconds_inference_and_save": round(elapsed_time, 3),
        })
        if position <= 5:  # собираем превьюшку из первых пяти результатов
            previews.append(preview_row(rgb, depth, valid, sample_id))
        print(f"{position}/{len(samples)}: {sample_id}, {elapsed_time:.1f} сек.", flush=True)

    sheet = Image.new("RGB", (608, 254 * len(previews)), "white")
    for i, row in enumerate(previews):
        sheet.paste(row, (0, 254 * i))
    sheet.save(PREVIEW_DIR / "samples.png")  # сохраняем превью
    report = {
        "status": "complete", "sample_count": len(records),
        "model": "MoGe-2 Small (moge-2-vits-normal)",
        "moge_revision": MOGE_REVISION, "weights": str(weights),
        "torch_version": torch.__version__, "device": DEVICE,
        "num_tokens": NUM_TOKENS, "precision": "float32",
        "depth_unit": "meters", "depth_format": "float32 npy",
        "output_size": "same as RGB", "apply_model_mask": False,
        "invalid_depth_value": 0, "intrinsics_coordinates": "normalized",
        "invalid_depth_pixels": sum(record["invalid_depth_pixels"] for record in records),
    }
    for name, data in (("moge_manifest.json", records), ("moge_report.json", report)):
        with (DATA_DIR / name).open("x", encoding="utf-8") as stream:  # x - создает файл и выдаст ошибку если уже есть
            json.dump(data, stream, ensure_ascii=False, indent=2)
    print(f"Готово: {DEPTH_DIR}", flush=True)


if __name__ == "__main__":
    predict()
