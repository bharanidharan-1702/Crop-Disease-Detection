import os
import shutil

SOURCE_DIRS = ["train", "valid"]
TARGET_DIR = "dataset"

os.makedirs(TARGET_DIR, exist_ok=True)

def convert(split):
    img_dir = os.path.join(split, "images")
    lbl_dir = os.path.join(split, "labels")

    for lbl in os.listdir(lbl_dir):
        with open(os.path.join(lbl_dir, lbl)) as f:
            line = f.readline().strip()
            if not line:
                continue
            class_id = line.split()[0]

        class_folder = os.path.join(TARGET_DIR, f"class_{class_id}")
        os.makedirs(class_folder, exist_ok=True)

        img_name = lbl.replace(".txt", ".jpg")
        img_path = os.path.join(img_dir, img_name)

        if os.path.exists(img_path):
            shutil.copy(img_path, class_folder)

for s in SOURCE_DIRS:
    convert(s)

print("✅ Conversion done. CNN dataset ready.")
