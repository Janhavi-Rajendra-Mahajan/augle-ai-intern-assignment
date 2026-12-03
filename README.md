# End-to-End Industrial Robotic Arm Detection & Agentic RAG Data Auditor

An end-to-end Computer Vision and Agentic AI pipeline built completely from scratch without off-the-shelf object detection backbones or high-level training wrappers. The system automates high-resolution dataset curation via Playwright, performs zero-shot COCO annotation using Grounding DINO, applies geometric OpenCV affine transformations, trains a custom Residual CNN in PyTorch, and provides an Agentic RAG Data Auditor powered by ChromaDB and Gemini Function Calling.

---

## Table of Contents
1. [System Architecture & Pipeline Overview](#1-system-architecture--pipeline-overview)
2. [Repository Structure](#2-repository-structure)
3. [Phase-by-Phase Technical Breakdown & Architectural Justification](#3-phase-by-phase-technical-breakdown--architectural-justification)
4. [Installation & Environment Setup](#4-installation--environment-setup)
5. [Step-by-Step Execution Guide](#5-step-by-step-execution-guide)
6. [Experimental Results & Audit Summary](#6-experimental-results--audit-summary)
7. [End-to-End Demo Run (Logged Outputs)](#7-end-to-end-demo-run-logged-outputs)

---

## 1. System Architecture & Pipeline Overview

```text
[Playwright Scraper] ──▶ 155 High-Res Robotic Arm Images
         │
         ▼
[Grounding DINO (Zero-Shot)] ──▶ Validated COCO JSON (505 Bounding Boxes)
         │
         ▼
[OpenCV 2x3 Affine Pipeline] ──▶ Resized (256x256), Normalized & Augmented Tensors
         │
         ▼
[Custom Residual CNN (From Scratch)] ──▶ Dual-Head Detection + TensorBoard + Early Stopping
         │
         ▼
[ChromaDB + Gemini Tool Calling] ──▶ Natural Language Dataset & Model Health Auditor

----------------------------------------------------------------------------------------------------

2. Repository Structure

Augle_AI_Final/
├── collect_and_annotate.py         # Phase 1: Playwright scraper, Grounding DINO auto-labeler & COCO validator
├── dataset.py                      # Phase 1 & 2: Custom OpenCV affine pipeline & PyTorch COCO Dataset/DataLoader
├── train.py                        # Phase 2: From-scratch Residual CNN, composite loss, Early Stopping & TensorBoard
├── llm_auditor.py                  # Phase 3: ChromaDB vector ingestion + Gemini Python Function Calling auditor
├── requirements.txt                # Strictly pinned Python package dependencies
├── README.md                       # Setup guide, architectural justification & end-to-end demo run logs
├── images/                         # 155 scraped high-resolution industrial robotic arm images
├── annotations/
│   └── annotations.json            # Schema-validated COCO JSON file (155 images, 505 annotations)
├── checkpoints/
│   └── best_robotic_arm_detector.pth # Best model weights saved at lowest validation loss (Epoch 17)
├── runs/
│   └── robotic_arm_detector/       # TensorBoard event logs (loss/IoU scalars & augmented sample images)
├── chroma_auditor_db/              # Persistent ChromaDB vector store (161 embedded audit chunks)
└── outputs/
    ├── preprocessed_sample.jpg     # Visual verification of OpenCV affine transformation on image & bbox
    ├── val_predictions.jpg         # Side-by-side Ground Truth (Green) vs. Predicted (Red) validation grid
    └── training_metrics.json       # Structured training telemetry ingested by the RAG Auditor

----------------------------------------------------------------------------------------------------

3. Phase-by-Phase Architecture & Design Justification

Phase 1 — 
Automated Collection & Zero-Shot Annotation (collect_and_annotate.py, dataset.py):Scraped 155 high-resolution images via Playwright Chromium and auto-labeled 505 bounding boxes using IDEA-Research/grounding-dino-tiny, validated strictly in COCO JSON format via pycocotools.Implemented a composed 2x3 OpenCV Affine Transformation matrix (cv2.warpAffine) for 256x256 letterbox resizing, normalization, rotation ($\pm 15^\circ$), scaling, and translation while updating bounding boxes and spatial masks accurately.

Phase 2 —
Custom PyTorch CNN & Training (train.py):Depth (9 Conv Layers): 1 stem + 4 residual stages (256 -> 128 -> 64 -> 32 -> 16 -> 8) provide a global receptive field for multi-joint robotic arms without overfitting on 155 images.Kernels (3x3 Spatial + 1x1 Shortcuts): 3x3 convolutions with SiLU and BatchNorm2d capture fine actuator/joint geometry efficiently, while 1x1 stride-2 projections align channels (32 -> 64 -> 128 -> 256).Skip Connections & Dual Head: Identity/projection skip connections prevent vanishing gradients; dual heads optimize composite loss (BCE + 2.0 * SmoothL1 + (1 - IoU)) with AdamW, CosineAnnealingLR, Early Stopping (patience=7), and TensorBoard image/metric logging.

Phase 3 —
Agentic RAG Data Auditor (llm_auditor.py):Indexed 161 chunks from annotations.json and training_metrics.json into ChromaDB (all-MiniLM-L6-v2).Enabled Gemini tool calling with two custom Python tools: find_suspiciously_small_boxes() and analyze_annotation_distribution().

----------------------------------------------------------------------------------------------------
4. Setup & Execution

### Prerequisites
* **Python:** Version `3.10+` (developed and verified on Python `3.13`).
* **Hardware:** Runs cleanly on CPU or CUDA-enabled GPU (automatically detected via `torch.device`).
* **API Key:** A valid Google Gemini API key (required only for Phase 3 LLM Auditor).

---

### Step 1: Clone Repository & Create Virtual Environment
Clone the private repository to your local machine and create an isolated Python virtual environment:

```bash
git clone <your-private-repo-url>
cd Augle_AI_Final

# Create virtual environment
python -m venv venv

# Activate on Windows (PowerShell):
.\venv\Scripts\Activate.ps1

# Activate on Linux / macOS:
source venv/bin/activate

### Step 2: Install Pinned Dependencies & Browser Binary
Install all strictly version-pinned packages from requirements.txt, followed by Playwright's headless Chromium binary:

# pip install --upgrade pip
# pip install -r requirements.txt
# playwright install chromium

### Step 3: Execute Phase 1 — Automated Data Collection & COCO Labeling
Run the scraper and zero-shot Grounding DINO pipeline to collect high-resolution robotic arm images, generate bounding boxes, and validate COCO JSON schema compliance:

#python collect_and_annotate.py

### Step 4: Verify Phase 1 & 2 — OpenCV Geometric Pipeline & DataLoader
Validate that image resizing (256x256), normalization, and 2x3 affine matrix augmentations preserve bounding box alignment and yield properly shaped PyTorch tensors:

# python dataset.py

### Step 5: Execute Phase 2 — Train Custom CNN from Scratch & Inspect TensorBoard
Train RoboticArmDetectorNet from scratch with the composite loss, cosine annealing scheduler, and early stopping:

# python train.py

To launch the live TensorBoard dashboard in your browser:

# tensorboard --logdir=runs

### Step 6: Execute Phase 3 — Agentic RAG Data Auditor & Tool Calling
Export your Gemini API key as an environment variable and run the ChromaDB + Gemini tool-calling auditor:

On Windows (PowerShell):
# $env:GEMINI_API_KEY="your_gemini_api_key_here"
python llm_auditor.py

----------------------------------------------------------------------------------------------------

## 5.Audit Summary 


1. Metric / Audit Check            Result

2. Dataset & Annotations           155 images (124 Train / 31 Val), 505 bounding boxes, 0 empty images (avg 3.26/image) 

3.Box Area Spread                 Min: 11,239.54 px² | Median: 296,629.08 px² | Max: 6,389,551.34 px² 

4.Small Boxes (<1% area)          0 flagged across 505 annotations

5. Training Performance            Best Val Loss: 0.5689 (Epoch 17) | Early Stopping: Epoch 24 | Best Val IoU: 0.4655 | Val Acc: 100.0%

----------------------------------------------------------------------------------------------------
## 6.End-to-End Demo Run (Logged Outputs)

### 1. Phase 1: Automated Collection, Auto-Labeling & COCO Schema Validation
<img width="737" height="637" alt="Screenshot 2026-12-04 004700" src="https://github.com/user-attachments/assets/00eb2470-ee98-4bda-8d93-8cf31a3fe01d" />

### 2. Phase 1 & 2: OpenCV Geometric Preprocessing & PyTorch DataLoader Check
<img width="846" height="122" alt="Screenshot 2026-12-04 004915" src="https://github.com/user-attachments/assets/5f2dd1c1-1f2d-4156-b8c9-46f4dd498130" />

### 3. Custom CNN Training Loop (with Early Stopping & TensorBoard) Plaintext
<img width="885" height="522" alt="Screenshot 2026-12-04 005025" src="https://github.com/user-attachments/assets/95f453c7-9d74-4706-8f93-d33850749adf" />

### 4. Phase 3: Agentic RAG Data Auditor & Dual Tool-Calling Output
<img width="1307" height="568" alt="Screenshot 2026-12-04 005337" src="https://github.com/user-attachments/assets/3e3a673f-ea08-4c2e-83df-4c129174aeaf" />





