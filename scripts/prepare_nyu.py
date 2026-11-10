"""
Суть:
Подготовка RGB, масок зеркал и эталонной глубины NYUv2 + Mirror3D.
Скрипт берет кривые сырые данные и делает из них эталон, на котором нейросеть сможет учиться исправлять ошибки.

На вход:
- Файл-контейнер .mat (сырые фото + их карты глубин + их названия).
- Папка Mirror3D (точные маски зеркал + точные поправки глубины).

На выходе:
- Папка prepared, внутри которой для каждого кадра лежат 5 идеально совпадающих по размеру файлов:
    rgb — обрезанное фото (608x456).
    gt_mirror_mask — идеальная маска зеркала.
    refined_depth — идеальная глубина (сложили исходную + поправку).
    valid_mask — метка, где глубина не сломалась (в каких-то может получиться отрицательная, мы их как раз отсекаем).
    (плюс отчеты manifest.json и report.json).
"""

import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

MAT_PATH = Path("D:/Datasets/raw/nyuv2/nyu_depth_v2_labeled.mat")
MIRROR_DIR = Path("D:/Datasets/raw/mirror3d/nyu")
OUTPUT_DIR = Path("D:/Datasets/prepared/mirror3d_nyu")


def png_array(path):
    # читаем PNG как массив чисел
    with Image.open(path) as image:
        return np.array(image)


def scene_name(mat, index):
    # получаем название сцены, чтобы позже разделить данные без пересечений
    reference = mat["scenes"][0, index]
    return "".join(chr(int(c)) for c in np.asarray(mat[reference]).ravel() if c)


def build_targets(depth_m, delta):
    # применяем поправку Mirror3D и отмечаем пиксели с корректной глубиной
    base_mm = (depth_m * 1000).astype(np.uint16)

    # отрицательные поправки хранятся как uint16, поэтому восстанавливаем знак
    signed_delta = delta.astype(np.uint16).view(np.int16).astype(np.int32)
    corrected_mm = base_mm.astype(np.int32) + signed_delta
    valid = (depth_m > 0) & (corrected_mm > 0) & (corrected_mm <= 65535)

    # невалидную глубину обнуляем
    corrected_mm = np.where(valid, corrected_mm, 0)
    return base_mm.astype(np.float32) / 1000, corrected_mm.astype(np.float32) / 1000, valid


def preview_row(rgb, mask, depth, valid, sample_id):
    # собираем превью из 3 кадров: сама фотография, маска поверх неё и глубина
    overlay = rgb.astype(np.float32).copy()
    overlay[mask] = 0.55 * overlay[mask] + 0.45 * np.array([255, 0, 0])
    low, high = np.percentile(depth[valid], [2, 98])
    gray = np.clip((depth - low) / max(float(high - low), 1e-6), 0, 1)
    gray = (gray * 255).astype(np.uint8)
    gray[~valid] = 0
    panels = (Image.fromarray(rgb), Image.fromarray(overlay.astype(np.uint8)),
              Image.fromarray(gray).convert("RGB"))
    row = Image.new("RGB", (912, 254), "white")
    for i, panel in enumerate(panels):
        row.paste(panel.resize((304, 228)), (i * 304, 26))
    ImageDraw.Draw(row).text((8, 6), f"{sample_id} | RGB                     GT mask (red)                     Refined depth", fill="black")
    return row


def prepare():
    # обрабатываем все размеченные кадры и сохраняем данные, превью и отчёт
    if any(path.is_file() for path in OUTPUT_DIR.rglob("*")):
        raise FileExistsError(f"Папка результата уже содержит файлы: {OUTPUT_DIR}")

    masks = sorted((MIRROR_DIR / "mirror_instance_mask_precise").glob("*.png"),
                   key=lambda path: int(path.stem))
    for name in ("rgb", "source_depth", "gt_mirror_mask", "refined_depth", "valid_mask", "previews"):
        (OUTPUT_DIR / name).mkdir(parents=True, exist_ok=True)

    records, previews = [], []
    with h5py.File(MAT_PATH, "r") as mat:
        # цикл по каждому кадру
        for position, mask_path in enumerate(masks, 1):
            sample_id = mask_path.stem
            index = int(sample_id)  # ID Mirror3D — индекс кадра в .mat, начиная с 0
            # обрезка как в Mirror3D: 640x480 -> 608x456
            rgb = np.asarray(mat["images"][index]).transpose(2, 1, 0)[12:468, 16:624]
            depth = np.asarray(mat["depths"][index]).T[12:468, 16:624]
            mask = png_array(mask_path) > 0
            delta = png_array(MIRROR_DIR / "delta_depth_precise" / f"{sample_id}.png")
            source, refined, valid = build_targets(depth, delta)

            Image.fromarray(rgb.astype(np.uint8)).save(OUTPUT_DIR / "rgb" / f"{sample_id}.png")
            Image.fromarray(mask.astype(np.uint8) * 255).save(OUTPUT_DIR / "gt_mirror_mask" / f"{sample_id}.png")
            Image.fromarray(valid.astype(np.uint8) * 255).save(OUTPUT_DIR / "valid_mask" / f"{sample_id}.png")
            np.save(OUTPUT_DIR / "source_depth" / f"{sample_id}.npy", source, allow_pickle=False)
            np.save(OUTPUT_DIR / "refined_depth" / f"{sample_id}.npy", refined, allow_pickle=False)

            records.append({
                "sample_id": sample_id, "mat_index": index, "scene_id": scene_name(mat, index),
                "rgb": f"rgb/{sample_id}.png",
                "gt_mirror_mask": f"gt_mirror_mask/{sample_id}.png",
                "source_depth": f"source_depth/{sample_id}.npy",
                "refined_depth": f"refined_depth/{sample_id}.npy",
                "valid_mask": f"valid_mask/{sample_id}.png",
                "valid_mirror_pixels": int(np.count_nonzero(mask & valid)),
                "invalid_mirror_pixels": int(np.count_nonzero(mask & ~valid)),
            })
            if position <= 5:
                previews.append(preview_row(rgb, mask, refined, valid, sample_id))
            if position % 10 == 0 or position == len(masks):
                print(f"Подготовлено {position}/{len(masks)}", flush=True)

    sheet = Image.new("RGB", (912, 254 * len(previews)), "white")
    for i, row in enumerate(previews):
        sheet.paste(row, (0, i * 254))
    sheet.save(OUTPUT_DIR / "previews" / "samples.png")

    report = {
        "status": "complete", "sample_count": len(records),
        "mat_indexing": "zero-based: mat_index = int(sample_id)",
        "scene_count": len({record["scene_id"] for record in records}),
        "width": 608, "height": 456, "depth_unit": "meters",
        "depth_format": "float32 npy", "mask_values": [0, 255],
        "crop_xyxy": [16, 12, 624, 468], "invalid_depth_value": 0,
        "invalid_mirror_pixels": sum(record["invalid_mirror_pixels"] for record in records),
        "source_depth_field": "depths (NYUv2 filled depth, not rawDepths)",
        "mat_source": str(MAT_PATH), "mirror_source": str(MIRROR_DIR),
    }
    for name, data in (("manifest.json", records), ("report.json", report)):
        with (OUTPUT_DIR / name).open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
    print(f"Готово: {OUTPUT_DIR}")


if __name__ == "__main__":
    prepare()
