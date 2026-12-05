
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

splits = ["train", "validation", "test"]

classes = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc"
]

total_images = 0

for split in splits:

    print("\n" + "=" * 40)
    print(split.upper())
    print("=" * 40)

    split_total = 0

    for class_name in classes:

        folder = os.path.join(
            DATASET_DIR,
            split,
            class_name
        )

        if not os.path.isdir(folder):
            print(class_name, ": FOLDER MISSING")
            continue

        images = [
            f for f in os.listdir(folder)
            if f.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp")
            )
        ]

        count = len(images)
        split_total += count

        print(f"{class_name}: {count} images")

    print("Total:", split_total)
    total_images += split_total

print("\nTOTAL DATASET IMAGES:", total_images)

if total_images > 0:
    print("Dataset verification completed!")
else:
    print("No images found. Check your dataset folders.")
