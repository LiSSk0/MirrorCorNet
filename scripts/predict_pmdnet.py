"""Предсказывает маски зеркал PMDNet для подготовленных RGB-изображений"""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from scripts.pmdnet_model import PMD


DATA_DIR = Path("D:/Datasets/prepared/mirror3d_nyu")
WEIGHTS_PATH = Path("D:/Datasets/weights/pmdnet/pmd.pth")
MASK_DIR = DATA_DIR / "pmd_mask"
PROBABILITY_DIR = DATA_DIR / "pmd_probability"
PREVIEW_DIR = DATA_DIR / "pmd_previews"

INPUT_SIZE = (416, 416)  # размер входа в официальном скрипте PMDNet
THRESHOLD = 0.5
CPU_THREADS = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    # загружаем готовые веса и включаем режим предсказания без обучения
    try:
        state = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    except RuntimeError as error:
        raise RuntimeError(f'Битые веса PMDNet. Указанный путь: {WEIGHTS_PATH}')
    model = PMD()
    model.load_state_dict(state, strict=True)
    return model.to(DEVICE).eval()


def prepare_image(image):
    # сжимаем RGB до INPUT_SIZE и нормализуем (как авторы PMDNet)
    resized = image.resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    # тензор 3×416×416, яркость переводим в 0-1
    tensor = torch.from_numpy(np.array(resized)).permute(2, 0, 1).float().div(255)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    # нормализуем каждый канал, добавляем измерение кол-ва картинок (1×3×416×416), переносим тензор на DEVICE
    return ((tensor - mean) / std).unsqueeze(0).to(DEVICE)


def save_prediction(sample_id, final, original_shape):
    # возвращаем вероятность к размеру RGB через билинейную интерполяцию
    probability = F.interpolate(final, size=original_shape, mode="bilinear", align_corners=False)
    probability = probability[0, 0].float().cpu().numpy()
    assert np.isfinite(probability).all() and probability.min() >= 0 and probability.max() <= 1
    # делаем и сохраняем маску
    mask = probability >= THRESHOLD
    np.save(PROBABILITY_DIR / f"{sample_id}.npy", probability, allow_pickle=False)
    Image.fromarray(mask.astype(np.uint8) * 255).save(MASK_DIR / f"{sample_id}.png")
    return probability, mask


def preview_row(rgb, mask, sample_id):
    # собираем строку превью: фотография, сама маска и маска поверх фото
    overlay = rgb.astype(np.float32).copy()
    overlay[mask] = 0.55 * overlay[mask] + 0.45 * np.array([255, 0, 0])
    panels = (Image.fromarray(rgb), Image.fromarray(mask.astype(np.uint8) * 255).convert("RGB"),
              Image.fromarray(overlay.astype(np.uint8)))
    row = Image.new("RGB", (912, 254), "white")
    for i, panel in enumerate(panels):
        row.paste(panel.resize((304, 228)), (304 * i, 26))
    ImageDraw.Draw(row).text((8, 6), f"{sample_id} | RGB                            PMDNet mask                            Overlay", fill="black")
    return row


@torch.inference_mode()
def predict():
    # обрабатываем все RGB поочереди и сохраняем предсказания
    samples = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    folders = (MASK_DIR, PROBABILITY_DIR, PREVIEW_DIR)
    if any(path.is_file() for folder in folders for path in folder.rglob("*")) or any(
        (DATA_DIR / name).exists() for name in ("pmd_manifest.json", "pmd_report.json")
    ):
        raise FileExistsError("Результаты PMDNet уже существуют, перезаписывать их не будем.")

    torch.set_num_threads(CPU_THREADS)
    model = load_model()
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    print(f"PMDNet; устройство: {DEVICE}; изображений: {len(samples)}")

    records, previews = [], []
    for position, sample in enumerate(samples, 1):
        sample_id = sample["sample_id"]
        with Image.open(DATA_DIR / sample["rgb"]) as image:
            image = image.convert("RGB")
            rgb = np.array(image)
            tensor = prepare_image(image)

        started_time = perf_counter()
        final = model(tensor)[-1]  # последний элемент - итоговая вероятность зеркала каждого пикселя
        probability, mask = save_prediction(sample_id, final, rgb.shape[:2])  # mask=True если пиксель - зеркало
        elapsed_time = perf_counter() - started_time
        records.append({
            "sample_id": sample_id, "rgb": sample["rgb"],
            "mask": f"pmd_mask/{sample_id}.png",
            "probability": f"pmd_probability/{sample_id}.npy",
            "mirror_pixels": int(np.count_nonzero(mask)),
            "seconds_inference_and_save": round(elapsed_time, 3),
        })
        if position <= 5:
            previews.append(preview_row(rgb, mask, sample_id))
        print(f"{position}/{len(samples)}: {sample_id}, {elapsed_time:.1f} сек.")

    sheet = Image.new("RGB", (912, 254 * len(previews)), "white")
    for i, row in enumerate(previews):
        sheet.paste(row, (0, 254 * i))
    sheet.save(PREVIEW_DIR / "samples.png")
    report = {
        "status": "complete", "sample_count": len(records), "model": "PMDNet",
        "weights": str(WEIGHTS_PATH), "device": DEVICE, "torch_version": torch.__version__,
        "input_size": list(INPUT_SIZE), "output_size": "same as RGB",
        "threshold": THRESHOLD, "mask_values": [0, 255], "probability_format": "float32 npy",
        "normalization_mean": [0.485, 0.456, 0.406], "normalization_std": [0.229, 0.224, 0.225],
        "probability_resize": "bilinear, align_corners=False", "crf": False,
        "source": "https://jiaying.link/cvpr2020-pgd/pmd_release.zip",
    }
    for name, data in (("pmd_manifest.json", records), ("pmd_report.json", report)):
        with (DATA_DIR / name).open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
    print(f"Готово: {MASK_DIR}")


if __name__ == "__main__":
    predict()
