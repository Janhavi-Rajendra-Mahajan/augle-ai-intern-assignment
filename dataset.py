import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class OpenCVAffineTransform:
    """
    Custom OpenCV preprocessing pipeline applying deterministic letterbox resizing,
    random affine augmentations (rotation, scaling, translation), and ImageNet
    normalization while mathematically transforming COCO bounding boxes via a 2x3
    homogeneous affine matrix.
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (256, 256),
        augment: bool = True,
        max_rotate_deg: float = 15.0,
        scale_range: Tuple[float, float] = (0.85, 1.15),
        translate_frac: float = 0.08,
    ) -> None:
        self.target_w, self.target_h = target_size
        self.augment = augment
        self.max_rotate_deg = max_rotate_deg
        self.scale_range = scale_range
        self.translate_frac = translate_frac

        # Standard ImageNet channel statistics
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def _build_affine_matrix(self, orig_w: int, orig_h: int) -> np.ndarray:
        """
        Compute a single composed 2x3 affine matrix mapping original image
        coordinates to target canvas coordinates with optional augmentation.
        """
        # 1. Base scaling + centering to target canvas
        base_scale = min(self.target_w / orig_w, self.target_h / orig_h)
        cx_in, cy_in = orig_w / 2.0, orig_h / 2.0
        cx_out, cy_out = self.target_w / 2.0, self.target_h / 2.0

        if self.augment:
            angle = random.uniform(-self.max_rotate_deg, self.max_rotate_deg)
            aug_scale = base_scale * random.uniform(*self.scale_range)
            tx = random.uniform(-self.translate_frac, self.translate_frac) * self.target_w
            ty = random.uniform(-self.translate_frac, self.translate_frac) * self.target_h
        else:
            angle = 0.0
            aug_scale = base_scale
            tx, ty = 0.0, 0.0

        # cv2.getRotationMatrix2D builds rotation + scale around (cx_in, cy_in)
        M = cv2.getRotationMatrix2D((cx_in, cy_in), angle, aug_scale)

        # Shift center from input center to target canvas center + random translation
        M[0, 2] += (cx_out - cx_in) + tx
        M[1, 2] += (cy_out - cy_in) + ty
        return M

    def _transform_boxes(self, boxes_xyxy: np.ndarray, M: np.ndarray) -> np.ndarray:
        """
        Project all 4 corners of each bounding box using the 2x3 affine matrix M,
        compute the tight axis-aligned bounding box, and clip to canvas boundaries.
        """
        if len(boxes_xyxy) == 0:
            return np.zeros((0, 4), dtype=np.float32)

        transformed = []
        for x1, y1, x2, y2 in boxes_xyxy:
            corners = np.array(
                [
                    [x1, y1, 1.0],
                    [x2, y1, 1.0],
                    [x2, y2, 1.0],
                    [x1, y2, 1.0],
                ],
                dtype=np.float32,
            )  # Shape: (4, 3)

            # Apply 2x3 affine transformation: (4, 3) @ (3, 2) -> (4, 2)
            warped_corners = corners @ M.T

            nx1 = np.clip(warped_corners[:, 0].min(), 0.0, float(self.target_w))
            ny1 = np.clip(warped_corners[:, 1].min(), 0.0, float(self.target_h))
            nx2 = np.clip(warped_corners[:, 0].max(), 0.0, float(self.target_w))
            ny2 = np.clip(warped_corners[:, 1].max(), 0.0, float(self.target_h))

            # Filter out boxes collapsed outside the frame
            if (nx2 - nx1) > 4.0 and (ny2 - ny1) > 4.0:
                transformed.append([nx1, ny1, nx2, ny2])

        if not transformed:
            return np.zeros((0, 4), dtype=np.float32)
        return np.array(transformed, dtype=np.float32)

    def __call__(
        self, image_bgr: np.ndarray, boxes_xywh: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_h, orig_w = image_bgr.shape[:2]

        # Convert COCO [x, y, w, h] -> [x1, y1, x2, y2]
        if len(boxes_xywh) > 0:
            boxes_xyxy = boxes_xywh.copy().astype(np.float32)
            boxes_xyxy[:, 2] = boxes_xyxy[:, 0] + boxes_xyxy[:, 2]
            boxes_xyxy[:, 3] = boxes_xyxy[:, 1] + boxes_xyxy[:, 3]
        else:
            boxes_xyxy = np.zeros((0, 4), dtype=np.float32)

        M = self._build_affine_matrix(orig_w, orig_h)

        # Apply single-pass OpenCV affine warp
        warped_bgr = cv2.warpAffine(
            image_bgr,
            M,
            (self.target_w, self.target_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(114, 114, 114),
        )

        warped_boxes_xyxy = self._transform_boxes(boxes_xyxy, M)

        # Normalize boxes to [0, 1] range for stable neural network regression
        if len(warped_boxes_xyxy) > 0:
            warped_boxes_xyxy[:, [0, 2]] /= float(self.target_w)
            warped_boxes_xyxy[:, [1, 3]] /= float(self.target_h)

        # BGR -> RGB, scale to [0, 1], and normalize with ImageNet mean/std
        image_rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        image_norm = (image_rgb - self.mean) / self.std

        # HWC -> CHW PyTorch Tensor
        image_tensor = torch.from_numpy(np.transpose(image_norm, (2, 0, 1))).float()
        boxes_tensor = torch.from_numpy(warped_boxes_xyxy).float()

        return image_tensor, boxes_tensor


class RoboticArmCOCODataset(Dataset):
    """
    From-scratch PyTorch Dataset parsing COCO JSON annotations and returning
    transformed images, primary target bounding box, presence label, and target mask.
    """

    def __init__(
        self,
        images_dir: str,
        annotation_json: str,
        image_ids: List[int] | None = None,
        target_size: Tuple[int, int] = (256, 256),
        augment: bool = True,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.target_size = target_size
        self.transform = OpenCVAffineTransform(target_size=target_size, augment=augment)

        with open(annotation_json, "r", encoding="utf-8") as f:
            coco_data = json.load(f)

        self.img_lookup: Dict[int, dict] = {
            img["id"]: img for img in coco_data.get("images", [])
        }
        self.anns_by_img: Dict[int, List[dict]] = {img_id: [] for img_id in self.img_lookup}
        for ann in coco_data.get("annotations", []):
            img_id = ann["image_id"]
            if img_id in self.anns_by_img:
                self.anns_by_img[img_id].append(ann)

        all_ids = sorted(self.img_lookup.keys())
        self.image_ids = image_ids if image_ids is not None else all_ids

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_id = self.image_ids[idx]
        img_info = self.img_lookup[img_id]
        img_path = self.images_dir / img_info["file_name"]

        image_bgr = cv2.imread(str(img_path))
        if image_bgr is None:
            raise FileNotFoundError(f"Could not read image at {img_path}")

        anns = self.anns_by_img.get(img_id, [])
        # Sort annotations by area descending so the primary robotic arm is first
        anns_sorted = sorted(anns, key=lambda a: a.get("area", 0.0), reverse=True)
        boxes_xywh = (
            np.array([a["bbox"] for a in anns_sorted], dtype=np.float32)
            if anns_sorted
            else np.zeros((0, 4), dtype=np.float32)
        )

        image_tensor, boxes_tensor = self.transform(image_bgr, boxes_xywh)

        # Build spatial foreground mask [1, H, W] from transformed boxes
        h, w = self.target_size[1], self.target_size[0]
        spatial_mask = torch.zeros((1, h, w), dtype=torch.float32)
        for box in boxes_tensor:
            x1 = int(box[0].item() * w)
            y1 = int(box[1].item() * h)
            x2 = int(box[2].item() * w)
            y2 = int(box[3].item() * h)
            spatial_mask[0, y1:y2, x1:x2] = 1.0

        # Primary bounding box [x1, y1, x2, y2] normalized and binary objectness target
        if len(boxes_tensor) > 0:
            primary_box = boxes_tensor[0]
            has_object = torch.tensor(1.0, dtype=torch.float32)
        else:
            primary_box = torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
            has_object = torch.tensor(0.0, dtype=torch.float32)

        return {
            "image": image_tensor,
            "bbox": primary_box,
            "has_object": has_object,
            "mask": spatial_mask,
            "image_id": torch.tensor(img_id, dtype=torch.long),
        }


def save_verification_preview(dataset: RoboticArmCOCODataset, out_path: str) -> None:
    """
    Verify OpenCV affine transformations visually by saving a sample image
    with its transformed bounding box drawn on the 256x256 canvas.
    """
    sample = dataset[0]
    img_tensor = sample["image"]
    bbox = sample["bbox"]

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img_denorm = (img_tensor * std + mean).clamp(0.0, 1.0)
    img_np = (img_denorm.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    h, w = img_bgr.shape[:2]
    x1, y1 = int(bbox[0].item() * w), int(bbox[1].item() * h)
    x2, y2 = int(bbox[2].item() * w), int(bbox[3].item() * h)
    cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(
        img_bgr,
        "robotic_arm (Affine Verified)",
        (max(x1, 5), max(y1 - 6, 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        1,
    )

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out_path, img_bgr)
    print(f"[VERIFIED] Saved OpenCV affine verification sample to: {out_path}")


if __name__ == "__main__":
    ds = RoboticArmCOCODataset(
        images_dir="images",
        annotation_json="annotations/annotations.json",
        augment=True,
    )
    loader = DataLoader(ds, batch_size=8, shuffle=True)
    batch = next(iter(loader))
    print(f"[INFO] Dataset size: {len(ds)} samples")
    print(f"[INFO] Batch image tensor shape: {batch['image'].shape}")
    print(f"[INFO] Batch bbox tensor shape: {batch['bbox'].shape}")
    save_verification_preview(ds, "outputs/preprocessed_sample.jpg")