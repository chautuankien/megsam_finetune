import os
import csv
import random
import numpy as np
import pydicom
import SimpleITK as sitk

# ---------- Config defaults ----------
HU_MIN = -1000
HU_MAX = 400

def _read_series_sorted_by_z(imgs_dir):
    """
    Read a DICOM series in imgs_dir as a 3D volume using SimpleITK.
    Returns volume with shape (H, W, Z) in HU (int16/float), sorted by slice order.

    Notes:
    - SimpleITK gathers files by SeriesInstanceUID and sorts by ImagePositionPatient automatically.
    - Many CT datasets will already have RescaleSlope/Intercept applied by the reader.
    - No resampling is performed; spacing/orientation are preserved as-is.
    """
    # Collect DICOM files
    reader = sitk.ImageSeriesReader()
    files = reader.GetGDCMSeriesFileNames(str(imgs_dir))
    if not files:
        raise FileNotFoundError(f"No DICOM series found in: {imgs_dir}")
    reader.SetFileNames(files)
    img = reader.Execute()  # SimpleITK tự áp RescaleSlope/Intercept → HU
    arr_zyx = sitk.GetArrayFromImage(img)     # numpy array with shape (Z, H, W)

    # (Z, H, W) -> (H, W, Z)
    vol = np.transpose(arr_zyx, (1, 2, 0)).astype(np.float32)

    return vol  # (H, W, Z)


def _clip_and_normalize_hu(vol_hu, hu_min=HU_MIN, hu_max=HU_MAX):
    """
    Clip HU to [hu_min, hu_max], then normalize to [0,1].
    """
    vol = np.clip(vol_hu, hu_min, hu_max)
    vol = (vol - hu_min) / float(hu_max - hu_min)
    vol = vol.astype(np.float32)
    return vol  # (H, W, Z), [0,1]


def _load_mask_npz(mask_npz_path):
    """
    Load 3D mask from .npz produced earlier: expected key 'mask'.
    Return as (H, W, Z) uint8 {0,1}.
    """
    data = np.load(mask_npz_path)
    m = data["gtv1"]  # (H, W, Z)
    # Ensure dtype and binary
    m = (m > 0).astype(np.uint8)
    # Ensure last axis is Z (slices)
    if m.ndim != 3:
        raise RuntimeError(f"Mask must be 3D: {mask_npz_path}")
    return m  # (H, W, Z)


def _select_slice_indices(mask_vol, m_neighbors=2, negatives_per_positive=1, seed=42):
    """
    From a 3D mask (H,W,Z), select slice indices:
      - all positive slices (any voxel >0),
      - ±m_neighbors around each positive,
      - negatives far from positives (> m_neighbors distance), sampled:
            K = min(len(far_neg), positives*negatives_per_positive)
    Return: sorted list of unique indices, and a dict {idx: label(0/1)}.
    """
    H, W, Z = mask_vol.shape
    pos_idxs = [z for z in range(Z) if mask_vol[..., z].any()]
    print(f"[DEBUG] Found {len(pos_idxs)} positive slices out of {Z} total.")

    keep = set(pos_idxs)
    # add neighbors
    for z in pos_idxs:
        for dz in range(-m_neighbors, m_neighbors + 1):
            nz = z + dz
            if 0 <= nz < Z:
                keep.add(nz)

    # far negatives: slices not in keep and not positive-neighbor region
    all_idxs = set(range(Z))
    far_neg = sorted(list(all_idxs - keep))

    # sample controlled negatives
    random.seed(seed)
    K = min(len(far_neg), max(0, len(pos_idxs) * negatives_per_positive))
    sampled_neg = set(random.sample(far_neg, K)) if K > 0 else set()
    print(f"[DEBUG] Selecting {K} negatives from {len(far_neg)} far negatives.")

    selected = sorted(list(keep.union(sampled_neg)))

    # labels: 1 if truly positive slice (mask any>0), else 0
    labels = {z: (1 if z in pos_idxs else 0) for z in selected}
    return selected, labels


def _ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def _append_pos_neg_line(csv_path, patient_id, pos_count, neg_count):
    """
    Append/update one patient's pos/neg stats into pos_neg_ratio.csv
    - Idempotent: removes any previous rows for the same patient_id.
    - Sorted: writes rows sorted by numeric suffix of patient_id (e.g., LUNG1-003 < LUNG1-012).
    - Overwrites the CSV file atomically (read -> modify -> write).
    Layout: patient_id,pos,neg,total,pos_ratio
    """
    # Load existing rows (skip empty lines, accept with/without header)
    rows = []
    if os.path.exists(csv_path):
        with open(csv_path, "r", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            for r in reader:
                if r and len(r) >= 1:
                    rows.append(r)

    # Remove any existing entries for this patient_id
    rows = [r for r in rows if r[0] != patient_id]

    # Prepare the new row
    total = pos_count + neg_count
    pos_ratio = (pos_count / total) if total > 0 else 0.0
    rows.append([patient_id, str(pos_count), str(neg_count), str(total), f"{pos_ratio:.6f}"])

    # Sort by numeric suffix of patient_id, fallback to lexical if parsing fails
    def pid_key(r):
        pid = r[0]
        try:
            return int(pid.split("-")[-1])
        except Exception:
            return pid
    rows.sort(key=pid_key)

    # Write back with header
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient_id", "pos", "neg", "total", "pos_ratio"])
        w.writerows(rows)


def process_patient(patient_dir, m_neighbors=2, negatives_per_positive=1, seed=42):
    """
    Process a single patient directory:
      - Read CT series from 'imgs'
      - Read 3D mask from 'mask/<patient_id>.npz'
      - Select slices as per policy
      - Save 2D CT and mask slices into 'slices/imgs' and 'slices/mask' with index.csv
    """
    print("\n")
    print("===" * 20)
    print(f"[INFO] Processing patient dir: {patient_dir}")

    imgs_dir = os.path.join(patient_dir, "imgs")
    mask_dir = os.path.join(patient_dir, "mask")

    # Infer patient_id from directory name
    patient_id = os.path.basename(patient_dir.rstrip("/"))
    mask_npz = os.path.join(mask_dir, f"{patient_id}.npz")
    if not os.path.exists(mask_npz):
        print(f"[INFO] Missing mask npz for {patient_id}, skip.")
        return

    # Load CT volume -> HU -> clip+normalize
    vol_hu = _read_series_sorted_by_z(imgs_dir)            # (H,W,Z), HU
    vol_img = _clip_and_normalize_hu(vol_hu)               # (H,W,Z), [0,1]
    print(f"[INFO] {patient_id}: Loaded CT volume {vol_img.shape} from {imgs_dir}")
    print(f"[INFO] {patient_id}: HU range [{vol_hu.min()}, {vol_hu.max()}], after norm [{vol_img.min()}, {vol_img.max()}]")

    # Load mask volume (H,W,Z)
    vol_mask = _load_mask_npz(mask_npz)                    # (H,W,Z), uint8

    # Basic sanity: Z dimension must match (no resample here by design)
    if vol_img.shape[2] != vol_mask.shape[2]:
        raise RuntimeError(
            f"Z mismatch for {patient_id}: CT Z={vol_img.shape[2]} vs Mask Z={vol_mask.shape[2]}"
        )

    # Select slices
    selected_idxs, labels = _select_slice_indices(
        vol_mask, m_neighbors=m_neighbors, negatives_per_positive=negatives_per_positive, seed=seed
    )
    print(f"[INFO] {patient_id}: selected {len(selected_idxs)} slices (from {vol_img.shape[2]} total)")

    # Prepare output dirs
    slices_root = os.path.join(patient_dir, "slices")
    slices_imgs = os.path.join(slices_root, "imgs")
    slices_mask = os.path.join(slices_root, "mask")
    _ensure_dir(slices_imgs)
    _ensure_dir(slices_mask)

    # Save slices as .npy; filenames keep original z index
    for z in selected_idxs:
        img2d = vol_img[..., z].astype(np.float32)     # [0,1]
        msk2d = vol_mask[..., z].astype(np.uint8)      # {0,1}

        np.save(os.path.join(slices_imgs, f"slice_{z:04d}.npy"), img2d)
        np.save(os.path.join(slices_mask, f"slice_{z:04d}.npy"), msk2d)

    # Write slices_index.csv (patient_id, slice_idx, label)
    index_csv = os.path.join(slices_root, "slices_index.csv")
    with open(index_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient_id", "slice_idx", "label"])  # label: 1=positive, 0=negative
        for z in selected_idxs:
            w.writerow([patient_id, z, labels[z]])

    print(f"[OK] Saved {len(selected_idxs)} slices for {patient_id} -> {slices_root}")

    # append pos/neg ratio to split-level CSV (train/ or val/ or test/) ---
    pos_count = sum(labels[z] for z in selected_idxs)
    neg_count = len(selected_idxs) - pos_count

    split_root = os.path.dirname(patient_dir)  # e.g., 'train' or 'val' or 'test'
    pn_csv_path = os.path.join(split_root, "pos_neg_ratio.csv")
    _append_pos_neg_line(pn_csv_path, patient_id, pos_count, neg_count)

    print(f"[OK] Appended pos/neg ratio to {pn_csv_path}")


def build_2d_slices(input_root, m_neighbors=2, negatives_per_positive=1, seed=42):
    """
    Walk through input_root and process every patient directory that has 'imgs' and 'mask'.
    """
    for root, dirs, files in os.walk(input_root):
        if os.path.basename(root) == "slices":
            continue
        # patient_dir should contain both 'imgs' and 'mask'
        if "imgs" in dirs and "mask" in dirs:
            process_patient(root, m_neighbors=m_neighbors,
                            negatives_per_positive=negatives_per_positive, seed=seed)

# ---------------- Example usage ----------------
if __name__ == "__main__":
    input_root = "/Users/chautuankien/Library/Mobile Documents/com~apple~CloudDocs/Projects/Study/Projects/medical_dataset/NSCLC-Radiomics/manifest-1603198545583/test_splits"  # e.g., has train/val/test/.../imgs and mask
    # m_neighbors = number of neighbor slices on each side of positives
    # negatives_per_positive = how many far negatives to keep per positive slice
    build_2d_slices(input_root, m_neighbors=2, negatives_per_positive=2, seed=42)
