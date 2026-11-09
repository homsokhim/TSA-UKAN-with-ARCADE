
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

# Project paths
ROOT = Path("datasets/arcade/stenosis")
SPLIT = "test"

IMAGE_DIR = ROOT / SPLIT / "images"
JSON_PATH = ROOT / SPLIT / "annotations" / f"{SPLIT}.json"

# Load COCO annotations
with open(JSON_PATH, "r", encoding="utf-8") as f:
    coco = json.load(f)

# Select an image that has stenosis annotations
annotations_by_image = {}

for ann in coco["annotations"]:
    if ann["category_id"] == 26:
        annotations_by_image.setdefault(
            ann["image_id"], []
        ).append(ann)

if not annotations_by_image:
    raise ValueError("No stenosis annotations found.")

image_id = sorted(annotations_by_image.keys())[0]

image_info = next(
    img for img in coco["images"]
    if img["id"] == image_id
)

image_path = IMAGE_DIR / image_info["file_name"]

# Load original image
original = Image.open(image_path).convert("RGB")
width, height = original.size

# Create binary mask
mask = Image.new("L", (width, height), 0)
draw = ImageDraw.Draw(mask)

for ann in annotations_by_image[image_id]:
    for polygon in ann["segmentation"]:
        if len(polygon) >= 6:
            points = [
                (polygon[i], polygon[i + 1])
                for i in range(0, len(polygon), 2)
            ]
            draw.polygon(points, fill=255)

# Convert to NumPy
original_np = np.array(original)
mask_np = np.array(mask)

# Create transparent red overlay
overlay = original_np.copy()

red = np.array([255, 0, 0], dtype=np.uint8)

alpha = 0.5
region = mask_np > 0

overlay[region] = (
    (1 - alpha) * original_np[region]
    + alpha * red
).astype(np.uint8)

# Display four panels
fig, axes = plt.subplots(1, 4, figsize=(18, 5))

axes[0].imshow(original_np, cmap="gray")
axes[0].set_title("Original Image")

axes[1].imshow(original_np, cmap="gray")

# Display only the annotated region
masked = np.ma.masked_where(mask_np == 0, mask_np)
axes[1].imshow(
    masked,
    cmap="Reds",
    alpha=0.8,
    vmin=1,
    vmax=255
)
axes[1].set_title("Ground Truth Polygon")

axes[2].imshow(mask_np, cmap="gray", vmin=0, vmax=255)
axes[2].set_title("Binary Mask")

axes[3].imshow(overlay)
axes[3].set_title("Stenosis Overlay")

for ax in axes:
    ax.axis("off")

plt.suptitle(
    f"ARCADE Stenosis | Image ID: {image_id}",
    fontsize=14
)
plt.tight_layout()

# Save visualization
output_dir = Path("results/figures")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "stenosis_annotation_check.png"

plt.savefig(output_path, dpi=200, bbox_inches="tight")
plt.show()

print("Image ID:", image_id)
print("Filename:", image_info["file_name"])
print("Image dimensions:", original.size)
print("Number of stenosis annotations:",
      len(annotations_by_image[image_id]))
print("Mask pixels:", np.count_nonzero(mask_np))
print("Saved:", output_path)
