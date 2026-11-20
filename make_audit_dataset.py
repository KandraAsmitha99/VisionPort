"""
VisionPort - Session 6
Synthetic Dataset Generator for Dataset Audit

Creates:
    data/audit/images/
    data/audit/annotations/instances.json

Does not modify data/idd/.
"""

import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


# --------------------------------------------------
# 1. RANDOM SEED
# --------------------------------------------------

random.seed(7)
rng = np.random.default_rng(7)


# --------------------------------------------------
# 2. DIRECTORY SETUP
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

IMAGE_DIR = ROOT / "data" / "audit" / "images"
ANN_DIR = ROOT / "data" / "audit" / "annotations"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)
ANN_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 3. IMAGE SETTINGS
# --------------------------------------------------

WIDTH = 640
HEIGHT = 360

categories = [
    {"id": 1, "name": "car"},
    {"id": 2, "name": "motorcycle"},
    {"id": 3, "name": "pedestrian"},
    {"id": 4, "name": "bus"},
    {"id": 5, "name": "truck"},
    {"id": 6, "name": "autorickshaw"}
]

colours = {
    1: (60, 60, 200),
    2: (60, 200, 60),
    3: (200, 150, 60),
    4: (200, 60, 60),
    5: (120, 120, 120),
    6: (230, 200, 40)
}


# --------------------------------------------------
# 4. DELIBERATE IMAGE PROBLEMS
# --------------------------------------------------

DARK = {10, 11, 12}
BLURRY = {20, 21, 22, 23}
CORRUPT = {30, 31}
MISSING = {40, 41}
SIZE_MISMATCH = {50}

NO_OBJECTS = {90, 91, 92, 93, 94}

autorickshaw_images = set(
    random.sample(range(1, 90), 5)
)


# --------------------------------------------------
# 5. GENERATE IMAGES AND ANNOTATIONS
# --------------------------------------------------

images = []
annotations = []

ann_id = 1

common_classes = (
    [1] * 45 +
    [2] * 25 +
    [3] * 15 +
    [4] * 6 +
    [5] * 9
)
for i in range(1, 101):

    name = f"img_{i:03d}.jpg"

    images.append({
        "id": i,
        "file_name": name,
        "width": WIDTH,
        "height": HEIGHT
    })

    # Generate textured background
    pixels = np.clip(
        rng.normal(150, 25, (HEIGHT, WIDTH, 3)),
        0,
        255
    )

    # Number of objects
    n = 0 if i in NO_OBJECTS else random.randint(2, 6)

    classes = [
        random.choice(common_classes)
        for _ in range(n)
    ]

    if i in autorickshaw_images and classes:
        classes[0] = 6

    # Generate object bounding boxes
    for cid in classes:

        bw = random.randint(40, 140)
        bh = random.randint(40, 120)

        x = random.randint(0, WIDTH - bw)
        y = random.randint(0, HEIGHT - bh)

        base = np.array(colours[cid], dtype=float)

        pixels[y:y + bh, x:x + bw] = np.clip(
            base + rng.normal(0, 18, (bh, bw, 3)),
            0,
            255
        )

        annotations.append({
            "id": ann_id,
            "image_id": i,
            "category_id": cid,
            "bbox": [x, y, bw, bh],
            "area": bw * bh,
            "iscrowd": 0
        })

        ann_id += 1

    picture = Image.fromarray(
        pixels.astype("uint8")
    )

    # Apply image defects
    if i in DARK:
        picture = Image.fromarray(
            (np.asarray(picture) * 0.2).astype("uint8")
        )

    if i in BLURRY:
        picture = picture.filter(
            ImageFilter.GaussianBlur(radius=6)
        )

    if i in SIZE_MISMATCH:
        picture = picture.resize(
            (WIDTH // 2, HEIGHT // 2)
        )

    if i in MISSING:
        continue

    if i in CORRUPT:
        (IMAGE_DIR / name).write_bytes(
            b"this is not a jpeg" * 20
        )
        continue

    picture.save(IMAGE_DIR / name, quality=92)


# --------------------------------------------------
# 6. ADD ANNOTATION DEFECTS
# --------------------------------------------------

def add(image_id, category_id, bbox, area=None):

    global ann_id

    annotations.append({
        "id": ann_id,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": bbox,
        "area": (
            area if area is not None
            else max(bbox[2], 0) * max(bbox[3], 0)
        ),
        "iscrowd": 0
    })

    ann_id += 1


# Zero width
add(60, 1, [100, 100, 0, 50])

# Zero height
add(61, 1, [200, 100, 60, 0])

# Box outside image
add(62, 1, [600, 300, 120, 100])

# Negative x coordinate
add(63, 2, [-20, 50, 80, 80])

# Box outside bottom edge
add(64, 3, [300, 330, 50, 60])

# Tiny boxes
add(65, 3, [100, 100, 4, 5])
add(66, 2, [300, 200, 6, 6])

# Duplicate bounding box
first_67 = next(
    a for a in annotations
    if a["image_id"] == 67
)

add(
    67,
    first_67["category_id"],
    list(first_67["bbox"])
)

# Unknown category
add(68, 99, [50, 50, 80, 60])

# Unknown image ID
add(999, 1, [50, 50, 80, 60])
# Incorrect area
add(
    69,
    1,
    [120, 120, 80, 60],
    area=9000
)


# --------------------------------------------------
# 7. SAVE COCO ANNOTATION JSON
# --------------------------------------------------

coco_data = {
    "images": images,
    "annotations": annotations,
    "categories": categories
}

annotation_file = ANN_DIR / "instances.json"

with open(annotation_file, "w", encoding="utf-8") as f:
    json.dump(coco_data, f, indent=4)


# --------------------------------------------------
# 8. FINAL OUTPUT
# --------------------------------------------------

print(
    f"Created {len(images)} image records "
    f"and {len(annotations)} annotations in data/audit/"
)

print(
    "Reminder: synthetic practice data with "
    "deliberate defects, not real traffic data."
)