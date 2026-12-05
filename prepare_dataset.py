
import os
import shutil
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# 1. Define dataset paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ORIGINAL_DIR = os.path.join(BASE_DIR, "original_dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "dataset")

CSV_PATH = os.path.join(
    ORIGINAL_DIR,
    "HAM10000_metadata.csv"
)

# 2. Check metadata file
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError("HAM10000_metadata.csv not found!")

# 3. Read metadata
df = pd.read_csv(CSV_PATH)

required_columns = ["image_id", "lesion_id", "dx"]

if not all(col in df.columns for col in required_columns):
    raise ValueError("Required metadata columns are missing!")

print("Total metadata records:", len(df))

# 4. Find all original images
image_paths = {}

for root, dirs, files in os.walk(ORIGINAL_DIR):
    for file in files:
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            image_id = os.path.splitext(file)[0]
            image_paths[image_id] = os.path.join(root, file)

# 5. Match metadata with image files
df["image_path"] = df["image_id"].map(image_paths)

missing = df["image_path"].isna().sum()

print("Images found:", len(df) - missing)
print("Images missing:", missing)

df = df.dropna(subset=["image_path"]).copy()

if df.empty:
    raise ValueError("No matching images found!")

# 6. Use lesion-level splitting to avoid data leakage
X = df["image_id"]
y = df["dx"]
groups = df["lesion_id"]

# First split: approximately 1/7 for testing
splitter1 = StratifiedGroupKFold(
    n_splits=7,
    shuffle=True,
    random_state=42
)

train_val_idx, test_idx = next(
    splitter1.split(X, y, groups)
)

train_val_df = df.iloc[train_val_idx].copy()
test_df = df.iloc[test_idx].copy()

# Second split: approximately 1/6 of remaining data for validation
splitter2 = StratifiedGroupKFold(
    n_splits=6,
    shuffle=True,
    random_state=42
)

train_idx, val_idx = next(
    splitter2.split(
        train_val_df["image_id"],
        train_val_df["dx"],
        train_val_df["lesion_id"]
    )
)

train_df = train_val_df.iloc[train_idx].copy()
val_df = train_val_df.iloc[val_idx].copy()

# 7. Check for overlapping lesions
assert set(train_df.lesion_id).isdisjoint(val_df.lesion_id)
assert set(train_df.lesion_id).isdisjoint(test_df.lesion_id)
assert set(val_df.lesion_id).isdisjoint(test_df.lesion_id)

# 8. Prepare output folders
splits = {
    "train": train_df,
    "validation": val_df,
    "test": test_df
}

# Stop if existing folders contain images
for split_name in splits:
    split_dir = os.path.join(OUTPUT_DIR, split_name)

    if os.path.exists(split_dir):
        for root, dirs, files in os.walk(split_dir):
            if any(
                f.lower().endswith((".jpg", ".jpeg", ".png"))
                for f in files
            ):
                raise RuntimeError(
                    f"{split_dir} already contains images. "
                    "Please back them up or clear them before running again."
                )

# 9. Copy images into class folders
for split_name, split_df in splits.items():

    print(f"\nPreparing {split_name}...")

    for _, row in split_df.iterrows():

        class_name = row["dx"]
        destination_dir = os.path.join(
            OUTPUT_DIR,
            split_name,
            class_name
        )

        os.makedirs(destination_dir, exist_ok=True)

        source = row["image_path"]

        destination = os.path.join(
            destination_dir,
            os.path.basename(source)
        )

        shutil.copy2(source, destination)

    print(f"{split_name} images copied:", len(split_df))

# 10. Display class distribution
print("\nCLASS DISTRIBUTION")

for split_name, split_df in splits.items():
    print(f"\n{split_name.upper()}")
    print(split_df["dx"].value_counts().sort_index())

print("\nDataset preparation completed successfully!")
