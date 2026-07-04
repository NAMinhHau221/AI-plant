import os
import shutil
import hashlib
import json
from collections import defaultdict

import cv2
from PIL import Image
import imagehash


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DATASET_ROOT = os.path.join(BASE_DIR, "../dataset/PlantVillage/")
CLEAN_DATASET_ROOT = os.path.join(BASE_DIR, "../dataset/PlantVillage_cleaned/")
REPORT_PATH = os.path.join(BASE_DIR, "../models/data_cleaning_report.json")

VALID_EXTS = (".png", ".jpg", ".jpeg")
MIN_WIDTH = 128
MIN_HEIGHT = 128
MIN_BLUR_SCORE = 30.0

# pHash near-duplicate removal threshold (Hamming distance)
PHASH_MAX_DISTANCE = 8


def file_sha256(path: str) -> str:

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def blur_score(path: str) -> float:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def phash_distance(path_a: str, hash_b) -> int | None:
    """Tính khoảng cách Hamming pHash giữa ảnh A và pHash đã có cho ảnh B."""
    try:
        with Image.open(path_a) as img_a:
            h_a = imagehash.phash(img_a)
        return int(h_a - hash_b)
    except Exception:
        return None


def compute_phash(path: str):
    """Tính pHash cho ảnh."""
    with Image.open(path) as img:
        return imagehash.phash(img)


def ensure_clean_dir(path: str) -> None:

    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path, exist_ok=True)


def main() -> None:
    ensure_clean_dir(CLEAN_DATASET_ROOT)
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)

    global_hashes = set()
    global_phashes = []  # list of imagehash objects kept
    report = {

        "raw_root": RAW_DATASET_ROOT,
        "clean_root": CLEAN_DATASET_ROOT,
        "rules": {
            "min_resolution": [MIN_WIDTH, MIN_HEIGHT],
            "min_blur_score": MIN_BLUR_SCORE,
            "remove_exact_duplicates_global": True,
            "remove_phash_near_duplicates_global": True,
            "phash_max_distance": PHASH_MAX_DISTANCE,
        },

        "summary": defaultdict(int),
        "by_class": {},
    }

    classes = sorted(
        d for d in os.listdir(RAW_DATASET_ROOT)
        if os.path.isdir(os.path.join(RAW_DATASET_ROOT, d))
    )

    for class_name in classes:
        src_dir = os.path.join(RAW_DATASET_ROOT, class_name)
        dst_dir = os.path.join(CLEAN_DATASET_ROOT, class_name)
        os.makedirs(dst_dir, exist_ok=True)

        class_stats = defaultdict(int)
        class_stats["class_name"] = class_name
        class_stats["kept_files"] = []
        class_stats["removed_files"] = []

        for fname in sorted(os.listdir(src_dir)):
            if not fname.lower().endswith(VALID_EXTS):
                class_stats["removed_invalid_ext"] += 1
                class_stats["removed_files"].append({"file": fname, "reason": "invalid_ext"})
                continue

            src_file = os.path.join(src_dir, fname)
            class_stats["raw_count"] += 1
            report["summary"]["raw_count"] += 1

            try:
                with Image.open(src_file) as img:
                    img.verify()
                with Image.open(src_file) as img2:
                    width, height = img2.size
            except Exception:
                class_stats["removed_corrupted"] += 1
                report["summary"]["removed_corrupted"] += 1
                class_stats["removed_files"].append({"file": fname, "reason": "corrupted"})
                continue

            if width < MIN_WIDTH or height < MIN_HEIGHT:
                class_stats["removed_small"] += 1
                report["summary"]["removed_small"] += 1
                class_stats["removed_files"].append(
                    {"file": fname, "reason": f"too_small_{width}x{height}"}
                )
                continue

            b_score = blur_score(src_file)
            if b_score < MIN_BLUR_SCORE:
                class_stats["removed_blurry"] += 1
                report["summary"]["removed_blurry"] += 1
                class_stats["removed_files"].append(
                    {"file": fname, "reason": f"blurry_{b_score:.2f}"}
                )
                continue

            digest = file_sha256(src_file)
            if digest in global_hashes:
                class_stats["removed_duplicate"] += 1
                report["summary"]["removed_duplicate"] += 1
                class_stats["removed_files"].append({"file": fname, "reason": "exact_duplicate"})
                continue

            # pHash near-duplicate check (global)
            try:
                candidate_phash = compute_phash(src_file)
            except Exception:
                # Nếu pHash tính lỗi thì giữ ảnh (tránh loại nhầm)
                candidate_phash = None

            if candidate_phash is not None and global_phashes:
                is_near_duplicate = False
                min_dist = None
                for kept_ph in global_phashes:
                    dist = int(candidate_phash - kept_ph)
                    if min_dist is None or dist < min_dist:
                        min_dist = dist
                    if dist <= PHASH_MAX_DISTANCE:
                        is_near_duplicate = True
                        break

                if is_near_duplicate:
                    class_stats["removed_phash_duplicate"] += 1
                    report["summary"]["removed_phash_duplicate"] += 1
                    class_stats["removed_files"].append({"file": fname, "reason": f"phash_near_duplicate_{min_dist}"})
                    continue

            global_hashes.add(digest)
            if candidate_phash is not None:
                global_phashes.append(candidate_phash)
            shutil.copy2(src_file, os.path.join(dst_dir, fname))
            class_stats["kept"] += 1
            report["summary"]["kept"] += 1
            class_stats["kept_files"].append(fname)


        report["by_class"][class_name] = dict(class_stats)

    report["summary"] = dict(report["summary"])
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("Data cleaning done.")
    print(f"Raw images: {report['summary'].get('raw_count', 0)}")
    print(f"Kept images: {report['summary'].get('kept', 0)}")
    print(f"Removed corrupted: {report['summary'].get('removed_corrupted', 0)}")
    print(f"Removed small: {report['summary'].get('removed_small', 0)}")
    print(f"Removed blurry: {report['summary'].get('removed_blurry', 0)}")
    print(f"Removed duplicate: {report['summary'].get('removed_duplicate', 0)}")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
