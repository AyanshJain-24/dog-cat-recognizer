import os
import zipfile


ZIP_NAME = "kagglecatsanddogs_5340.zip"
TARGET_DIR = "./PetImages"

if os.path.exists(ZIP_NAME):
    print("Extracting dataset...")
    with zipfile.ZipFile(ZIP_NAME, 'r') as zip_ref:
        zip_ref.extractall(".")
    print("Extracted successfully!")
    
    # Check folders
    if os.path.exists(TARGET_DIR):
        print("Classes found:", os.listdir(TARGET_DIR))
else:
    print(f"File {ZIP_NAME} not found. Make sure it is in your project folder.")

