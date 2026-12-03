import json
import os
from pathlib import Path
from typing import Any, Dict, List

import chromadb
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer


# ================= CONFIGURATION =================

COCO_PATH = Path("annotations/annotations.json")
METRICS_PATH = Path("outputs/training_metrics.json")
CHROMA_DIR = Path("chroma_auditor_db")


# ================= STEP 1: INGESTION & VECTOR STORE =================

def build_vector_store() -> tuple[chromadb.Collection, SentenceTransformer]:
    """Chunk COCO annotations and training metrics, embed locally, and store in ChromaDB."""
    print("\n======================================")
    print(" PHASE 3: RAG INGESTION & VECTOR STORE")
    print("======================================")

    with open(COCO_PATH, "r", encoding="utf-8") as f:
        coco = json.load(f)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Reset collection cleanly on each run
    try:
        client.delete_collection("dataset_audit")
    except Exception:
        pass
    collection = client.create_collection(name="dataset_audit")

    documents: List[str] = []
    metadatas: List[Dict[str, Any]] = []
    ids: List[str] = []

    # 1. Chunk Training Metrics Log
    res = metrics["results"]
    documents.append(
        f"Training Summary: Model {metrics['model_architecture']} trained on "
        f"{metrics['dataset_split']['train_samples']} train and {metrics['dataset_split']['val_samples']} val images. "
        f"Best Validation Loss: {res['best_val_loss']} at epoch {res['best_epoch']}, "
        f"Best Validation IoU: {res['best_val_iou']}, Validation Accuracy: {res['val_classification_accuracy']*100:.1f}%. "
        f"Early stopping triggered at epoch {res['stopped_epoch']}."
    )
    metadatas.append({"source": "training_metrics", "type": "summary"})
    ids.append("metrics_summary")

    for ep in metrics["epoch_history"]:
        documents.append(
            f"Epoch {ep['epoch']} Metrics: Train Loss={ep['train_loss']}, "
            f"Val Loss={ep['val_loss']}, Val IoU={ep['val_iou']}."
        )
        metadatas.append({"source": "training_metrics", "epoch": ep["epoch"]})
        ids.append(f"epoch_{ep['epoch']}")

    # 2. Chunk COCO Dataset Metadata & Per-Image Annotation Summaries
    img_map = {img["id"]: img for img in coco["images"]}
    anns_by_img: Dict[int, list] = {img_id: [] for img_id in img_map}
    for ann in coco["annotations"]:
        anns_by_img[ann["image_id"]].append(ann)

    documents.append(
        f"COCO Dataset Overview: Category='{coco['categories'][0]['name']}', "
        f"Total Images={len(coco['images'])}, Total Annotations={len(coco['annotations'])}."
    )
    metadatas.append({"source": "coco_json", "type": "overview"})
    ids.append("coco_overview")

    for img_id, img_info in img_map.items():
        anns = anns_by_img[img_id]
        areas = [round(a["area"], 1) for a in anns]
        scores = [a.get("score", 0.0) for a in anns]
        chunk_text = (
            f"Image ID {img_id} ({img_info['file_name']}, {img_info['width']}x{img_info['height']}): "
            f"Contains {len(anns)} robotic_arm annotations. "
            f"Bounding box areas (px^2): {areas}. Confidence scores: {scores}."
        )
        documents.append(chunk_text)
        metadatas.append({"source": "coco_json", "image_id": img_id})
        ids.append(f"img_{img_id}")

    embeddings = embedder.encode(documents).tolist()
    collection.add(documents=documents, embeddings=embeddings, metadatas=metadatas, ids=ids)
    print(f"[INFO] Embedded and indexed {len(documents)} chunks into ChromaDB at '{CHROMA_DIR}'.")
    return collection, embedder


# ================= STEP 2: CUSTOM PYTHON AUDIT TOOLS =================

def find_suspiciously_small_boxes(min_area_ratio: float = 0.01) -> str:
    """
    Parse COCO JSON and compute bounding box area relative to total image area.
    Flags annotations whose area ratio is below min_area_ratio as suspiciously small.
    """
    with open(COCO_PATH, "r", encoding="utf-8") as f:
        coco = json.load(f)

    img_map = {img["id"]: img for img in coco["images"]}
    flagged = []

    for ann in coco["annotations"]:
        img = img_map[ann["image_id"]]
        img_area = float(img["width"] * img["height"])
        box_area = float(ann["area"])
        ratio = box_area / img_area

        if ratio < min_area_ratio:
            flagged.append({
                "annotation_id": ann["id"],
                "file_name": img["file_name"],
                "bbox": ann["bbox"],
                "box_area_px": round(box_area, 2),
                "area_pct_of_image": round(ratio * 100, 3),
                "confidence": ann.get("score", None),
            })

    result = {
        "threshold_pct": round(min_area_ratio * 100, 2),
        "total_annotations_checked": len(coco["annotations"]),
        "suspicious_small_count": len(flagged),
        "sample_flagged_boxes": flagged[:8],
    }
    return json.dumps(result, indent=2)


def analyze_annotation_distribution() -> str:
    """
    Parse COCO JSON to compute class balance, images with zero annotations,
    average boxes per image, and min/median/max bounding box area statistics.
    """
    with open(COCO_PATH, "r", encoding="utf-8") as f:
        coco = json.load(f)

    img_ids = [img["id"] for img in coco["images"]]
    counts = {i: 0 for i in img_ids}
    areas = []

    for ann in coco["annotations"]:
        counts[ann["image_id"]] += 1
        areas.append(float(ann["area"]))

    zero_ann_images = [i for i, c in counts.items() if c == 0]
    areas_sorted = sorted(areas)
    median_area = areas_sorted[len(areas_sorted) // 2] if areas_sorted else 0.0

    stats = {
        "category": coco["categories"][0]["name"],
        "total_images": len(img_ids),
        "total_annotations": len(areas),
        "images_with_zero_annotations": len(zero_ann_images),
        "avg_annotations_per_image": round(len(areas) / max(len(img_ids), 1), 2),
        "max_annotations_in_single_image": max(counts.values()) if counts else 0,
        "min_box_area_px": round(min(areas_sorted), 2) if areas_sorted else 0.0,
        "median_box_area_px": round(median_area, 2),
        "max_box_area_px": round(max(areas_sorted), 2) if areas_sorted else 0.0,
    }
    return json.dumps(stats, indent=2)


# ================= STEP 3: AGENTIC RAG + TOOL CALLING DEMO =================

def run_agentic_auditor() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        print("[ERROR] Please set GEMINI_API_KEY first! Example:")
        print('  $env:GEMINI_API_KEY="your_api_key_here"')
        return

    collection, embedder = build_vector_store()
    client = genai.Client()

    # Two distinct natural-language audit queries demonstrating RAG + Tool Calling
    demo_queries = [
        "1) Audit our COCO dataset for suspiciously small bounding boxes (less than 1% of image area) and summarize what you find.",
        "2) Analyze the annotation distribution across all 155 images (any empty images, average boxes per image, and area spread) and compare it with our model's best validation IoU from the training logs.",
    ]

    for query in demo_queries:
        print("\n--------------------------------------------------------------")
        print(f"[USER QUERY] {query}")
        print("--------------------------------------------------------------")

        # Retrieve top-5 grounded context chunks from ChromaDB
        q_emb = embedder.encode([query]).tolist()
        retrieved = collection.query(query_embeddings=q_emb, n_results=5)
        context_block = "\n".join(f"- {doc}" for doc in retrieved["documents"][0])

        system_prompt = (
            "You are an AI Computer Vision Data Auditor. Ground your answers strictly in the "
            "retrieved RAG context and always call the provided Python audit tools when asked to "
            "inspect bounding box areas, small boxes, or dataset distribution statistics.\n\n"
            f"Retrieved Context:\n{context_block}"
        )

        # Gemini automatically invokes the Python functions and synthesizes the final audit report
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=query,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                tools=[find_suspiciously_small_boxes, analyze_annotation_distribution],
                temperature=0.1,
            ),
        )

        print(f"\n[AUDITOR RESPONSE]\n{response.text}")


if __name__ == "__main__":
    run_agentic_auditor()