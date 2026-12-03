import random
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from dataset import RoboticArmCOCODataset


# ================= REPRODUCIBILITY =================

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ================= CUSTOM CNN ARCHITECTURE (FROM SCRATCH) =================

class ResidualConvBlock(nn.Module):
    """Custom residual convolutional block built from scratch without pretrained weights."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.silu(out + self.shortcut(x))
        return out


class RoboticArmDetectorNet(nn.Module):
    """
    Custom dual-head neural network for industrial robotic arm detection:
      1. Objectness classification logit (presence of robotic arm)
      2. Normalized bounding box regression [x1, y1, x2, y2] in [0, 1]
    """

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),  # 256 -> 128
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.stage1 = ResidualConvBlock(32, 64, stride=2)    # 128 -> 64
        self.stage2 = ResidualConvBlock(64, 128, stride=2)   # 64 -> 32
        self.stage3 = ResidualConvBlock(128, 256, stride=2)  # 32 -> 16
        self.stage4 = ResidualConvBlock(256, 256, stride=2)  # 16 -> 8

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head_shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.2),
        )
        self.cls_head = nn.Linear(128, 1)
        self.bbox_head = nn.Linear(128, 4)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.stem(x)
        feat = self.stage1(feat)
        feat = self.stage2(feat)
        feat = self.stage3(feat)
        feat = self.stage4(feat)
        emb = self.head_shared(self.pool(feat))

        cls_logit = self.cls_head(emb).squeeze(-1)
        pred_boxes = torch.sigmoid(self.bbox_head(emb))

        # Enforce x1 <= x2 and y1 <= y2 for valid box geometry
        x1 = torch.min(pred_boxes[:, 0], pred_boxes[:, 2])
        y1 = torch.min(pred_boxes[:, 1], pred_boxes[:, 3])
        x2 = torch.max(pred_boxes[:, 0], pred_boxes[:, 2])
        y2 = torch.max(pred_boxes[:, 1], pred_boxes[:, 3])
        ordered_boxes = torch.stack([x1, y1, x2, y2], dim=-1)

        return cls_logit, ordered_boxes


# ================= METRICS & LOSS =================

def compute_batch_iou(pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
    """Compute element-wise Intersection over Union (IoU) for [x1, y1, x2, y2] boxes."""
    inter_x1 = torch.max(pred_boxes[:, 0], target_boxes[:, 0])
    inter_y1 = torch.max(pred_boxes[:, 1], target_boxes[:, 1])
    inter_x2 = torch.min(pred_boxes[:, 2], target_boxes[:, 2])
    inter_y2 = torch.min(pred_boxes[:, 3], target_boxes[:, 3])

    inter_w = (inter_x2 - inter_x1).clamp(min=0.0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0.0)
    inter_area = inter_w * inter_h

    pred_area = (pred_boxes[:, 2] - pred_boxes[:, 0]).clamp(min=0.0) * (
        pred_boxes[:, 3] - pred_boxes[:, 1]
    ).clamp(min=0.0)
    target_area = (target_boxes[:, 2] - target_boxes[:, 0]).clamp(min=0.0) * (
        target_boxes[:, 3] - target_boxes[:, 1]
    ).clamp(min=0.0)

    union_area = pred_area + target_area - inter_area + 1e-6
    return inter_area / union_area


def detection_loss(
    cls_logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    has_object: torch.Tensor,
    target_boxes: torch.Tensor,
) -> Tuple[torch.Tensor, float]:
    """Combined BCE classification loss + Smooth L1 & IoU localization loss."""
    bce_loss = F.binary_cross_entropy_with_logits(cls_logits, has_object)

    fg_mask = has_object > 0.5
    if fg_mask.any():
        l1_loss = F.smooth_l1_loss(pred_boxes[fg_mask], target_boxes[fg_mask])
        ious = compute_batch_iou(pred_boxes[fg_mask], target_boxes[fg_mask])
        iou_loss = 1.0 - ious.mean()
        mean_iou = float(ious.mean().item())
    else:
        l1_loss = torch.tensor(0.0, device=cls_logits.device)
        iou_loss = torch.tensor(0.0, device=cls_logits.device)
        mean_iou = 0.0

    total_loss = bce_loss + 2.0 * l1_loss + iou_loss
    return total_loss, mean_iou


# ================= VISUALIZATION & TENSORBOARD IMAGE HELPER =================

def render_augmented_sample_tensor(
    img_tensor: torch.Tensor, gt_box: torch.Tensor, pred_box: torch.Tensor | None = None
) -> torch.Tensor:
    """Denormalize an image tensor and draw GT (green) & optional Predicted (red) boxes in CHW RGB [0,1]."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img_denorm = (img_tensor.cpu() * std + mean).clamp(0.0, 1.0)
    img_np = (img_denorm.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]

    gx1, gy1, gx2, gy2 = (
        int(gt_box[0].item() * w),
        int(gt_box[1].item() * h),
        int(gt_box[2].item() * w),
        int(gt_box[3].item() * h),
    )
    cv2.rectangle(img_bgr, (gx1, gy1), (gx2, gy2), (0, 255, 0), 2)

    if pred_box is not None:
        px1, py1, px2, py2 = (
            int(pred_box[0].item() * w),
            int(pred_box[1].item() * h),
            int(pred_box[2].item() * w),
            int(pred_box[3].item() * h),
        )
        cv2.rectangle(img_bgr, (px1, py1), (px2, py2), (0, 0, 255), 2)

    img_rgb_out = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(img_rgb_out).permute(2, 0, 1).float() / 255.0


def save_prediction_grid(
    model: nn.Module,
    val_dataset: RoboticArmCOCODataset,
    device: torch.device,
    out_path: str = "outputs/val_predictions.jpg",
) -> None:
    """Save a 4-sample side-by-side comparison of Ground Truth (green) vs Predicted (red) boxes."""
    model.eval()
    panels = []

    with torch.no_grad():
        for i in range(min(4, len(val_dataset))):
            sample = val_dataset[i]
            img_t = sample["image"].unsqueeze(0).to(device)
            _, pred_box = model(img_t)
            vis_chw = render_augmented_sample_tensor(sample["image"], sample["bbox"], pred_box[0].cpu())
            vis_bgr = cv2.cvtColor((vis_chw.permute(1, 2, 0).numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.putText(vis_bgr, "GT:Green | Pred:Red", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            panels.append(vis_bgr)

    if panels:
        grid = np.hstack(panels)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(out_path, grid)
        print(f"[INFO] Saved validation prediction visual grid to: {out_path}")


# ================= MANUAL TRAINING & VALIDATION LOOP =================

def train() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build train/val split (80% train, 20% validation)
    full_probe = RoboticArmCOCODataset("images", "annotations/annotations.json", augment=False)
    all_ids = full_probe.image_ids.copy()
    random.shuffle(all_ids)
    split_idx = int(0.8 * len(all_ids))
    train_ids, val_ids = all_ids[:split_idx], all_ids[split_idx:]

    train_dataset = RoboticArmCOCODataset(
        "images", "annotations/annotations.json", image_ids=train_ids, augment=True
    )
    val_dataset = RoboticArmCOCODataset(
        "images", "annotations/annotations.json", image_ids=val_ids, augment=False
    )

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)

    model = RoboticArmDetectorNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

    writer = SummaryWriter(log_dir="runs/robotic_arm_detector")
    Path("checkpoints").mkdir(exist_ok=True)

    epochs = 30
    best_val_loss = float("inf")
    best_val_iou = 0.0
    patience = 7
    epochs_without_improvement = 0

    print("\n======================================")
    print(" PHASE 2: CUSTOM CNN TRAINING LOOP")
    print("======================================")
    print(f"Device: {device} | Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")

    for epoch in range(1, epochs + 1):
        # --- Training Step ---
        model.train()
        train_loss_sum = 0.0
        train_iou_sum = 0.0
        train_batches = 0
        logged_aug_sample = None

        for batch in train_loader:
            images = batch["image"].to(device)
            target_boxes = batch["bbox"].to(device)
            has_object = batch["has_object"].to(device)

            if logged_aug_sample is None:
                logged_aug_sample = (batch["image"][0], batch["bbox"][0])

            optimizer.zero_grad()
            cls_logits, pred_boxes = model(images)
            loss, batch_iou = detection_loss(cls_logits, pred_boxes, has_object, target_boxes)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()
            train_iou_sum += batch_iou
            train_batches += 1

        scheduler.step()
        avg_train_loss = train_loss_sum / max(train_batches, 1)
        avg_train_iou = train_iou_sum / max(train_batches, 1)

        # --- Validation Step ---
        model.eval()
        val_loss_sum = 0.0
        val_iou_sum = 0.0
        val_correct = 0
        val_total = 0
        val_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                target_boxes = batch["bbox"].to(device)
                has_object = batch["has_object"].to(device)

                cls_logits, pred_boxes = model(images)
                loss, batch_iou = detection_loss(cls_logits, pred_boxes, has_object, target_boxes)

                preds_cls = (torch.sigmoid(cls_logits) >= 0.5).float()
                val_correct += int((preds_cls == has_object).sum().item())
                val_total += has_object.size(0)

                val_loss_sum += loss.item()
                val_iou_sum += batch_iou
                val_batches += 1

        avg_val_loss = val_loss_sum / max(val_batches, 1)
        avg_val_iou = val_iou_sum / max(val_batches, 1)
        val_acc = val_correct / max(val_total, 1)

        # Log scalars and augmented sample images to TensorBoard at each epoch checkpoint
        writer.add_scalar("Loss/Train", avg_train_loss, epoch)
        writer.add_scalar("Loss/Validation", avg_val_loss, epoch)
        writer.add_scalar("Metrics/Train_IoU", avg_train_iou, epoch)
        writer.add_scalar("Metrics/Val_IoU", avg_val_iou, epoch)
        writer.add_scalar("Metrics/Val_Accuracy", val_acc, epoch)

        if logged_aug_sample is not None:
            aug_vis = render_augmented_sample_tensor(logged_aug_sample[0], logged_aug_sample[1])
            writer.add_image("Samples/Augmented_Training_Input", aug_vis, epoch)

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
            f"Val IoU: {avg_val_iou:.4f} | Val Acc: {val_acc * 100:.1f}%"
        )

        # Checkpoint saving & Early Stopping check
        if avg_val_loss < best_val_loss - 1e-4:
            best_val_loss = avg_val_loss
            best_val_iou = max(best_val_iou, avg_val_iou)
            epochs_without_improvement = 0
            torch.save(model.state_dict(), "checkpoints/best_robotic_arm_detector.pth")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"[EARLY STOPPING] No validation loss improvement for {patience} epochs. Stopping at epoch {epoch}.")
                break

    writer.close()
    save_prediction_grid(model, val_dataset, device)
    print(f"\n[TRAINING COMPLETE] Best Validation Loss: {best_val_loss:.4f} | Best Val IoU: {best_val_iou:.4f}")
    print("[INFO] Model checkpoint saved at: checkpoints/best_robotic_arm_detector.pth")


if __name__ == "__main__":
    train()