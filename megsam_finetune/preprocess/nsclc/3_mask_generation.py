import os
import numpy as np
import pydicom
import highdicom as hd

def build_seg_masks_inplace(input_dir: str):
    """
    Walk into every 'seg' folder under input_dir, read SEG .dcm,
    extract 'GTV-1' segment via highdicom, and save mask next to 'seg':
      <...>/<patient_id>/mask/<patient_id>.npz
    """

    for root, dirs, files in os.walk(input_dir):
        # Only process folders literally named 'seg'
        if os.path.basename(root) != "seg":
            continue

        # Parent folder is the patient folder (e.g., train/LUNG1-005)
        patient_dir = os.path.dirname(root)
        patient_id = os.path.basename(patient_dir)
        print("===" * 10)
        print(f"[INFO] Processing patient: {patient_id}")

        # Output mask path: <patient_dir>/mask/<patient_id>.npz
        mask_dir = os.path.join(patient_dir, "mask")
        os.makedirs(mask_dir, exist_ok=True)
        out_path = os.path.join(mask_dir, f"{patient_id}.npz")

        # Expect SEG .dcm inside seg folder
        dcm_files = [f for f in files if f.lower().endswith(".dcm")]
        if not dcm_files:
            print(f"[WARN] No .dcm in seg folder: {root}")
            continue

        saved = False  # track if we saved a mask for this patient

        for fname in dcm_files:
            seg_path = os.path.join(root, fname)

            # Read DICOM and check modality
            ds = pydicom.dcmread(seg_path)  # simple read, no fallback
            if getattr(ds, "Modality", None) != "SEG":
                print(f"[INFO] Not SEG modality in: {seg_path}")
                continue

            # Build highdicom Segmentation object from dataset
            seg = hd.seg.Segmentation.from_dataset(ds)

            # Get 4D array (x, y, z, n_segments)
            vol = seg.get_volume().array

            # Loop over segments to find 'GTV-1'
            n_segments = seg.number_of_segments
            print(f"[INFO] Found {n_segments} segments in: {seg_path}")
            found_gtv1 = False
            for i in range(n_segments):
                segment_description = seg.get_segment_description(i+1)
                desc = getattr(segment_description, "SegmentDescription", None)
                if desc == "GTV-1":
                    # Slice the i-th segment volume and binarize
                    mask = (vol[..., i] > 0).astype(np.uint8)
                    mask = np.transpose(mask, (1, 2, 0))  # (X, Y, Z)
                    np.savez_compressed(out_path, gtv1=mask)
                    print(f"[OK] Saved GTV-1 mask: {out_path}")
                    saved = True
                    found_gtv1 = True
                    break

            if not found_gtv1:
                print(f"[INFO] 'GTV-1' not found in: {seg_path}")

        if not saved:
            print(f"[INFO] No mask saved for {patient_id}")

if __name__ == "__main__":
    # Example
    input_dir = "/Users/chautuankien/Library/Mobile Documents/com~apple~CloudDocs/Projects/Study/Projects/medical_dataset/NSCLC-Radiomics/manifest-1603198545583/test_splits"  #
    build_seg_masks_inplace(input_dir)
