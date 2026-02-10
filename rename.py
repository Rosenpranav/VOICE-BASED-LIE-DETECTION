import os

# Path to your dataset folder
DATASET_PATH = "dataset"   # change this if needed

for folder in os.listdir(DATASET_PATH):
    old_path = os.path.join(DATASET_PATH, folder)

    # Check if it is a directory
    if os.path.isdir(old_path):
        # Split folder name
        parts = folder.split("_")

        if len(parts) > 1:
            new_name = parts[1]  # emotion part
            new_path = os.path.join(DATASET_PATH, new_name)

            # If folder already exists, skip (to avoid overwrite error)
            if not os.path.exists(new_path):
                os.rename(old_path, new_path)
                print(f"Renamed: {folder} → {new_name}")
            else:
                print(f"Skipped (already exists): {new_name}")

print("Renaming completed ✅")
