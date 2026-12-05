import os
from PIL import Image

data_dir = "./PetImages"
removed_count = 0

print("Running full pixel decode scan...")

for root, _, files in os.walk(data_dir):
    for file in files:
        file_path = os.path.join(root, file)
        try:
            with Image.open(file_path) as img:
                img.convert("RGB")  # Forces full pixel decode just like PyTorch
        except Exception:
            print(f"Removing corrupt file: {file_path}")
            os.remove(file_path)
            removed_count += 1

print(f"\nCleanup complete! Removed {removed_count} corrupted file(s).")