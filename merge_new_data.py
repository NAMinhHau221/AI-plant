import os
import argparse
import shutil
import hashlib
import json
from collections import defaultdict

import cv2
from PIL import Image
import imagehash



VALID_EXTS         = (".png", ".jpg", ".jpeg")
MIN_WIDTH          = 128
MIN_HEIGHT         = 128
MIN_BLUR_SCORE     = 30.0
PHASH_MAX_DISTANCE = 8   # Hamming distance để loại near-duplicate


# Đường dẫn mặc định
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CLEANED = os.path.join(BASE_DIR, "../dataset/PlantVillage_cleaned")
DEFAULT_REPORT  = os.path.join(BASE_DIR, "../models/merge_report.json")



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


def compute_phash(path: str):
    with Image.open(path) as img:
        return imagehash.phash(img)



def build_existing_index(cleaned_root: str):
    """
    Quét toàn bộ PlantVillage_cleaned, trả về:
        existing_hashes  – set SHA-256 (exact duplicate)
        existing_phashes – list imagehash object (near-duplicate)
    """
    print("  Đang quét dữ liệu đã có trong PlantVillage_cleaned...")
    existing_hashes  = set()
    existing_phashes = []

    for class_name in sorted(os.listdir(cleaned_root)):
        class_dir = os.path.join(cleaned_root, class_name)
        if not os.path.isdir(class_dir):
            continue
        for fname in os.listdir(class_dir):
            if not fname.lower().endswith(VALID_EXTS):
                continue
            fpath = os.path.join(class_dir, fname)
            try:
                existing_hashes.add(file_sha256(fpath))
                existing_phashes.append(compute_phash(fpath))
            except Exception:
                pass

    print(f"  → {len(existing_hashes)} ảnh đã có (dùng để kiểm tra trùng lặp)")
    return existing_hashes, existing_phashes



def main():
    parser = argparse.ArgumentParser(
        description="Làm sạch và merge dữ liệu mới vào PlantVillage_cleaned"
    )
    parser.add_argument(
        "--new_data", required=True,
        help="Đường dẫn thư mục dữ liệu mới (có sub-folder theo class)"
    )
    parser.add_argument(
        "--cleaned_root", default=DEFAULT_CLEANED,
        help=f"Đường dẫn PlantVillage_cleaned (mặc định: {DEFAULT_CLEANED})"
    )
    parser.add_argument(
        "--report", default=DEFAULT_REPORT,
        help=f"Đường dẫn lưu report JSON (mặc định: {DEFAULT_REPORT})"
    )
    parser.add_argument(
        "--skip_dedup_with_existing", action="store_true",
        help="Bỏ qua kiểm tra trùng với ảnh CŨ (nhanh hơn nhưng có thể bị trùng)"
    )
    args = parser.parse_args()

    new_data_root = os.path.abspath(args.new_data)
    cleaned_root  = os.path.abspath(args.cleaned_root)

    if not os.path.isdir(new_data_root):
        raise FileNotFoundError(f"Không tìm thấy thư mục: {new_data_root}")
    if not os.path.isdir(cleaned_root):
        raise FileNotFoundError(f"Không tìm thấy PlantVillage_cleaned: {cleaned_root}")

    os.makedirs(os.path.dirname(args.report), exist_ok=True)

    if args.skip_dedup_with_existing:
        print("  [!] Bỏ qua kiểm tra trùng với ảnh cũ (--skip_dedup_with_existing)")
        existing_hashes  = set()
        existing_phashes = []
    else:
        existing_hashes, existing_phashes = build_existing_index(cleaned_root)

    # Pool hash cho ảnh mới (tránh trùng trong chính batch mới)
    new_hashes  = set()
    new_phashes = []

    report = {
        "new_data_root" : new_data_root,
        "cleaned_root"  : cleaned_root,
        "summary"       : defaultdict(int),
        "by_class"      : {},
    }

    class_dirs = sorted(
        d for d in os.listdir(new_data_root)
        if os.path.isdir(os.path.join(new_data_root, d))
    )

    if not class_dirs:
        print("  [!] Không tìm thấy sub-folder nào trong --new_data. Kiểm tra lại cấu trúc.")
        return

    # Thông báo class mới
    existing_classes = set(
        d for d in os.listdir(cleaned_root)
        if os.path.isdir(os.path.join(cleaned_root, d))
    )
    new_classes = set(class_dirs) - existing_classes
    if new_classes:
        print(f"\n  [INFO] Phát hiện class MỚI (chưa có trong PlantVillage_cleaned):")
        for c in sorted(new_classes):
            print(f"         + {c}")
        print("  → Các class mới sẽ được tạo tự động.\n")

    for class_name in class_dirs:
        src_dir = os.path.join(new_data_root, class_name)
        dst_dir = os.path.join(cleaned_root, class_name)
        os.makedirs(dst_dir, exist_ok=True)

        stats = defaultdict(int)
        stats["class_name"]    = class_name
        stats["kept_files"]    = []
        stats["removed_files"] = []

        all_files = sorted(
            f for f in os.listdir(src_dir)
            if f.lower().endswith(VALID_EXTS)
        )

        for fname in all_files:
            src_file = os.path.join(src_dir, fname)
            stats["raw_count"] += 1
            report["summary"]["raw_count"] += 1

            # 1) Kiểm tra file hợp lệ / kích thước
            try:
                with Image.open(src_file) as img:
                    img.verify()
                with Image.open(src_file) as img2:
                    width, height = img2.size
            except Exception:
                stats["removed_corrupted"] += 1
                report["summary"]["removed_corrupted"] += 1
                stats["removed_files"].append({"file": fname, "reason": "corrupted"})
                continue

            if width < MIN_WIDTH or height < MIN_HEIGHT:
                stats["removed_small"] += 1
                report["summary"]["removed_small"] += 1
                stats["removed_files"].append(
                    {"file": fname, "reason": f"too_small_{width}x{height}"}
                )
                continue

            # 2) Blur
            b = blur_score(src_file)
            if b < MIN_BLUR_SCORE:
                stats["removed_blurry"] += 1
                report["summary"]["removed_blurry"] += 1
                stats["removed_files"].append({"file": fname, "reason": f"blurry_{b:.2f}"})
                continue

            # 3) Exact duplicate (SHA-256)
            digest = file_sha256(src_file)
            if digest in existing_hashes or digest in new_hashes:
                stats["removed_duplicate"] += 1
                report["summary"]["removed_duplicate"] += 1
                stats["removed_files"].append({"file": fname, "reason": "exact_duplicate"})
                continue

            # 4) pHash near-duplicate
            try:
                ph = compute_phash(src_file)
            except Exception:
                ph = None

            if ph is not None:
                all_phashes = existing_phashes + new_phashes
                is_near_dup = False
                min_dist    = None
                for kph in all_phashes:
                    dist = int(ph - kph)
                    if min_dist is None or dist < min_dist:
                        min_dist = dist
                    if dist <= PHASH_MAX_DISTANCE:
                        is_near_dup = True
                        break

                if is_near_dup:
                    stats["removed_phash_duplicate"] += 1
                    report["summary"]["removed_phash_duplicate"] += 1
                    stats["removed_files"].append(
                        {"file": fname, "reason": f"phash_near_duplicate_{min_dist}"}
                    )
                    continue

            # 5) Copy – tránh ghi đè file trùng tên
            dst_fname = fname
            dst_file  = os.path.join(dst_dir, dst_fname)
            if os.path.exists(dst_file):
                short_hash = digest[:6]
                name, ext  = os.path.splitext(fname)
                dst_fname  = f"new_{short_hash}_{name}{ext}"
                dst_file   = os.path.join(dst_dir, dst_fname)

            shutil.copy2(src_file, dst_file)

            new_hashes.add(digest)
            if ph is not None:
                new_phashes.append(ph)

            stats["kept"] += 1
            report["summary"]["kept"] += 1
            stats["kept_files"].append(dst_fname)

        report["by_class"][class_name] = dict(stats)
        kept    = stats["kept"]
        removed = stats["raw_count"] - kept
        print(f"  [{class_name}]  raw={stats['raw_count']}  kept={kept}  removed={removed}")

    report["summary"] = dict(report["summary"])
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    s = report["summary"]
    print("\n" + "─" * 60)
    print("  MERGE XONG!")
    print(f"  Ảnh mới raw      : {s.get('raw_count', 0)}")
    print(f"  Ảnh được thêm    : {s.get('kept', 0)}")
    print(f"  Loại corrupted   : {s.get('removed_corrupted', 0)}")
    print(f"  Loại nhỏ         : {s.get('removed_small', 0)}")
    print(f"  Loại mờ          : {s.get('removed_blurry', 0)}")
    print(f"  Loại trùng exact : {s.get('removed_duplicate', 0)}")
    print(f"  Loại trùng pHash : {s.get('removed_phash_duplicate', 0)}")
    print(f"  Report           : {args.report}")
    print("─" * 60)
    print("\n  Bước tiếp theo: chạy lại  python train_model.py")


if __name__ == "__main__":
    main()
