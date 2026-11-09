from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

image_dir = Path("datasets/arcade/stenosis/train/images")

filenames = ["218.png", "738.png", "888.png"]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, filename in zip(axes, filenames):
    image_path = image_dir / filename

    image = Image.open(image_path).convert("L")

    ax.imshow(image, cmap="gray")
    ax.set_title(filename)
    ax.axis("off")

plt.suptitle("ARCADE Stenosis - Images Without Annotations")
plt.tight_layout()
plt.show()
