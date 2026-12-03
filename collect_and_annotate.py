import hashlib
import io
import json
import re
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from playwright.sync_api import sync_playwright
from pycocotools.coco import COCO
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


# ================= CONFIGURATION =================

TARGET_IMAGES = 155
MIN_WIDTH = 600
MIN_HEIGHT = 450

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "images"
ANNOTATION_DIR = ROOT / "annotations"
COCO_JSON_FILE = ANNOTATION_DIR / "annotations.json"

for folder in [IMAGE_DIR, ANNOTATION_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

SEARCH_QUERIES = [
    "KUKA KR industrial robot arm",
    "ABB IRB 6700 robotic arm",
    "FANUC M-20iA robot arm",
    "Universal Robots UR10 robotic arm",
    "Yaskawa Motoman welding robot arm",
    "Kawasaki industrial robot arm",
]


def get_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_and_save(data: bytes, save_path: Path) -> tuple[bool, int, int]:
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
        w, h = img.size
        if w < MIN_WIDTH or h < MIN_HEIGHT:
            return False, w, h
        img.save(save_path, format="JPEG", quality=95)
        return True, w, h
    except (UnidentifiedImageError, OSError, ValueError):
        return False, 0, 0


# ================= STEP 1: PLAYWRIGHT IMAGE COLLECTION =================

def collect_images() -> list[Path]:
    existing_files = sorted([
        p for p in IMAGE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])
    hashes = {get_hash(p.read_bytes()) for p in existing_files}
    next_number = len(existing_files) + 1

    print("\n======================================")
    print(" STEP 1: PLAYWRIGHT ROBOTICS SCRAPER")
    print("======================================")
    print(f"Existing images: {len(hashes)} | Target: {TARGET_IMAGES}")

    if len(hashes) >= TARGET_IMAGES:
        print("[INFO] Target image count already satisfied. Skipping scraping.")
        return existing_files

    seen_urls = set()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1920, "height": 1080},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
            ),
        )
        page = context.new_page()

        for query in SEARCH_QUERIES:
            if len(hashes) >= TARGET_IMAGES:
                break

            print(f"\n[SEARCH] Scraping images for: '{query}'")
            search_url = (
                f"https://www.bing.com/images/search?q={query.replace(' ', '+')}"
                f"&qft=+filterui:imagesize-large+filterui:photo-photo&form=IRFLTR"
            )
            page.goto(search_url, timeout=60000, wait_until="domcontentloaded")
            page.wait_for_timeout(2500)

            for _ in range(6):
                page.mouse.wheel(0, 4000)
                page.wait_for_timeout(1000)

            candidate_urls = page.evaluate("""() => {
                const links = Array.from(document.querySelectorAll('a.iusc'));
                const urls = [];
                for (const a of links) {
                    const m = a.getAttribute('m');
                    if (m) {
                        try {
                            const data = JSON.parse(m);
                            if (data.murl) urls.push(data.murl);
                        } catch (e) {}
                    }
                }
                return urls;
            }""")

            print(f"[INFO] Found {len(candidate_urls)} high-res URLs for '{query}'")

            for img_url in candidate_urls:
                if len(hashes) >= TARGET_IMAGES:
                    break

                if img_url in seen_urls:
                    continue
                seen_urls.add(img_url)

                if not re.search(r"\.(jpg|jpeg|png)", img_url, re.IGNORECASE):
                    continue

                try:
                    response = context.request.get(img_url, timeout=10000)
                    if not response.ok:
                        continue

                    img_bytes = response.body()
                    file_hash = get_hash(img_bytes)
                    if file_hash in hashes:
                        continue

                    filename = f"robotic_arm_{next_number:03d}.jpg"
                    output_path = IMAGE_DIR / filename

                    valid, w, h = validate_and_save(img_bytes, output_path)
                    if not valid:
                        continue

                    hashes.add(file_hash)
                    next_number += 1
                    print(f"[{len(hashes)}/{TARGET_IMAGES}] Saved: {filename} ({w}x{h})")

                except Exception:
                    continue

        browser.close()

    all_images = sorted([
        p for p in IMAGE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])
    print(f"\n[COLLECTION COMPLETE] Total valid images: {len(all_images)}")
    return all_images


# ================= STEP 2: GROUNDING DINO AUTO-LABELING =================

def generate_coco_annotations(image_paths: list[Path]) -> None:
    print("\n======================================")
    print(" STEP 2: ZERO-SHOT AUTO-LABELING")
    print("======================================")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Loading Grounding DINO on device: {device}...")

    model_id = "IDEA-Research/grounding-dino-tiny"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)

    coco_dataset = {
        "info": {
            "description": "Industrial Robotic Arms Zero-Shot Dataset",
            "version": "1.0",
            "year": 2026,
            "contributor": "Janhavi Mahajan",
        },
        "licenses": [{"id": 1, "name": "Public/Research", "url": "https://creativecommons.org/"}],
        "categories": [{"id": 1, "name": "robotic_arm", "supercategory": "industrial_machinery"}],
        "images": [],
        "annotations": [],
    }

    text_prompt = "industrial robotic arm. robot arm."
    annotation_id = 1

    for img_id, img_path in enumerate(image_paths, start=1):
        try:
            image = Image.open(img_path).convert("RGB")
            width, height = image.size

            coco_dataset["images"].append({
                "id": img_id,
                "file_name": img_path.name,
                "width": width,
                "height": height,
                "license": 1,
            })

            inputs = processor(images=image, text=text_prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)

            # Updated parameter name 'threshold' for newer transformers versions
            results = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=0.30,
                text_threshold=0.25,
                target_sizes=[(height, width)],
            )[0]

            for box, score in zip(results["boxes"], results["scores"]):
                x_min, y_min, x_max, y_max = box.tolist()
                box_w = round(x_max - x_min, 2)
                box_h = round(y_max - y_min, 2)
                area = round(box_w * box_h, 2)

                if box_w <= 5 or box_h <= 5:
                    continue

                coco_dataset["annotations"].append({
                    "id": annotation_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": [round(x_min, 2), round(y_min, 2), box_w, box_h],
                    "area": area,
                    "iscrowd": 0,
                    "score": round(float(score), 4),
                })
                annotation_id += 1

            if img_id % 15 == 0 or img_id == len(image_paths):
                print(f"[ANNOTATED] {img_id}/{len(image_paths)} images completed.")

        except Exception as e:
            print(f"[WARNING] Error processing {img_path.name}: {e}")

    with open(COCO_JSON_FILE, "w", encoding="utf-8") as f:
        json.dump(coco_dataset, f, indent=4)

    print(f"\n[SUCCESS] COCO JSON saved at: {COCO_JSON_FILE}")


# ================= STEP 3: SCHEMA VALIDATION =================

def validate_coco_schema() -> None:
    print("\n======================================")
    print(" STEP 3: COCO SCHEMA VALIDATION")
    print("======================================")
    coco = COCO(str(COCO_JSON_FILE))
    print(
        f"[VALIDATION PASSED] Total Images: {len(coco.getImgIds())} | "
        f"Total Annotations: {len(coco.getAnnIds())}"
    )


if __name__ == "__main__":
    try:
        images = collect_images()
        if images:
            generate_coco_annotations(images)
            validate_coco_schema()
    except KeyboardInterrupt:
        print("\nStopped safely by user.")