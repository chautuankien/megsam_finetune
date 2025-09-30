import os
import random
import csv
import shutil

def split_dataset(input_dir, out_dir, seed=42,
                  train_ratio=0.75, val_ratio=0.10, test_ratio=0.15, max_folders=None):
    """
    Split dataset into train/val/test and copy patient folders with CT and SEG data.

    Parameters
    ----------
    input_dir : str
        Path to original dataset (LUNG1-001 -> LUNG1-422).
    out_dir : str
        Path to save split dataset.
    seed : int
        Random seed for reproducibility.
    train_ratio, val_ratio, test_ratio : float
        Ratios for splitting dataset.
    """


    # Collect all patient folders
    patients = [d for d in os.listdir(input_dir) if d.startswith("LUNG1-")]
    patients.sort()
    if max_folders is not None:
        patients = patients[:max_folders]
    num_patients = len(patients)
    print(f"Found {num_patients} patients (using max_folders={max_folders}).")

    # Shuffle patients with seed
    random.seed(seed)
    random.shuffle(patients)

    # Calculate split sizes
    train_size = int(train_ratio * num_patients)
    val_size = int(val_ratio * num_patients)
    test_size = num_patients - train_size - val_size
    print(f"Splitting into train/val/test: {train_size}/{val_size}/{test_size}")

    train_patients = patients[:train_size]
    val_patients = patients[train_size:train_size + val_size]
    test_patients = patients[train_size + val_size:]

    splits = {"train": train_patients, "val": val_patients, "test": test_patients}

    # Prepare CSV file
    csv_path = os.path.join(out_dir, "dataset_split.csv")
    os.makedirs(out_dir, exist_ok=True)

    # Ghi vào CSV, sort patient_id theo split
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["patient_id", "split", "seed"])
        for split in ["train", "val", "test"]:
            plist = splits[split]
            for pid in sorted(plist):
                writer.writerow([pid, split, seed])

    print(f"✅ Saved split index to {csv_path}")

    # Copy data according to split
    for split, plist in splits.items():
        for pid in plist:
            patient_in = os.path.join(input_dir, pid)
            patient_out = os.path.join(out_dir, split, pid)

            imgs_out = os.path.join(patient_out, "imgs")
            seg_out = os.path.join(patient_out, "seg")
            os.makedirs(imgs_out, exist_ok=True)
            os.makedirs(seg_out, exist_ok=True)

            # Walk through patient folder
            for root, dirs, files in os.walk(patient_in):
                dcm_files = [f for f in files if f.lower().endswith(".dcm")]
                if len(dcm_files) > 1:
                    # CT data
                    for f in dcm_files:
                        src = os.path.join(root, f)
                        dst = os.path.join(imgs_out, f)
                        shutil.copy2(src, dst)
                elif os.path.basename(root).startswith("300.000000-Segmentation-"):
                    # SEG data
                    for f in dcm_files:
                        src = os.path.join(root, f)
                        dst = os.path.join(seg_out, f)
                        shutil.copy2(src, dst)

            print(f"Copied patient {pid} -> {split}")

    print("✅ Dataset split and copy finished!")


# Example usage
if __name__ == "__main__":
    input_dir = "/Users/chautuankien/Library/Mobile Documents/com~apple~CloudDocs/Projects/Study/Projects/medical_dataset/NSCLC-Radiomics/manifest-1603198545583/NSCLC-Radiomics"
    out_dir = "/Users/chautuankien/Library/Mobile Documents/com~apple~CloudDocs/Projects/Study/Projects/medical_dataset/NSCLC-Radiomics/manifest-1603198545583/test_splits"
    # Ví dụ: chỉ split cho 200 folder đầu tiên
    split_dataset(input_dir, out_dir, seed=42, max_folders=10)
