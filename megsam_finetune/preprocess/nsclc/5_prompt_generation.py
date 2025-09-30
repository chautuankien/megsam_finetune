import os
import json
import numpy as np
from pathlib import Path

# ----------------------- config -----------------------
MARGIN_MIN, MARGIN_MAX = 6, 10   # box margin range (inclusive)
K_POS_MIN, K_POS_MAX = 2, 4      # positive points per slice (uniform random in [2,4])
K_NEG_NEAR = 2                   # negatives from near-boundary ring
K_NEG_FAR  = 2                   # negatives from far background
NEAR_RADIUS = 2                  # dilation radius (in pixels) for near ring
SEED = 42                        # base seed for determinism

# ----------------------- utils ------------------------
def _shift_bool(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """
    Shift a boolean 2D array by (dy, dx) with zero padding (no wrap-around).

    Parameters
    ----------
    a : np.ndarray (H, W), dtype=bool
        Input binary mask.
    dy : int
        Vertical shift: positive = shift down, negative = shift up.
    dx : int
        Horizontal shift: positive = shift right, negative = shift left.

    Returns
    -------
    out : np.ndarray (H, W), dtype=bool
        Shifted mask. Pixels shifted out of bounds are dropped; new areas are False.
    """
    H, W = a.shape

    # Allocate an all-false canvas for the shifted output (zero padding).
    out = np.zeros_like(a, dtype=bool)

    # Compute the source window in `a` that will be copied.
    # If we shift down (dy>0), top rows of the source are "lost", so source starts at 0
    # and destination starts at dy. If we shift up (dy<0), the top of the source must be
    # clipped by -dy, and destination starts at 0.
    y0_src = max(0, -dy)
    y1_src = min(H, H - dy)  # exclusive end (Python slicing)
    x0_src = max(0, -dx)
    x1_src = min(W, W - dx)

    # Compute the destination window in `out` where the source window will be placed.
    y0_dst = max(0, dy)
    y1_dst = y0_dst + (y1_src - y0_src)
    x0_dst = max(0, dx)
    x1_dst = x0_dst + (x1_src - x0_src)

    # Only copy if the intersection is non-empty (shift might be too large to leave overlap).
    if y1_src > y0_src and x1_src > x0_src:
        out[y0_dst:y1_dst, x0_dst:x1_dst] = a[y0_src:y1_src, x0_src:x1_src]

    return out


def _dilate_bool(mask: np.ndarray, r: int) -> np.ndarray:
    """
    Binary dilation using an 8-neighborhood, repeated `r` times.
    Each iteration expands the foreground by one pixel in all 8 directions
    (up, down, left, right, and the four diagonals). Repeating `r` times
    approximates dilation with a Chebyshev-radius `r` (a (2r+1)x(2r+1) square SE).

    Parameters
    ----------
    mask : np.ndarray (H, W), dtype=bool
        Input binary mask.
    r : int
        Number of dilation iterations (radius).

    Returns
    -------
    np.ndarray (H, W), dtype=bool
        Dilated mask.
    """
    m = mask.astype(bool)

    for _ in range(r):
        # Start with current mask (dilation includes itself).
        acc = m.copy()

        # 8-neighborhood offsets: all combinations in {-1,0,1}^2 except (0,0).
        # Shifting by each offset and OR-ing them forms a full 3x3 dilation step.
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                acc |= _shift_bool(m, dy, dx)

        # Use the accumulated result as the new mask for the next iteration.
        m = acc

    return m

def _rng_for(patient_id: str, z: int, seed: int = SEED) -> np.random.RandomState:
    key = f"{patient_id}-{z}-{seed}"
    h = hash(key) & 0xFFFFFFFF
    return np.random.RandomState(h)

def _bbox_from_mask(mask: np.ndarray, margin: int) -> tuple:
    """Return (x0,y0,x1,y1) inclusive bbox with margin clamped to image."""
    ys, xs = np.nonzero(mask)
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    H, W = mask.shape
    x0 = max(0, x0 - margin)
    y0 = max(0, y0 - margin)
    x1 = min(W - 1, x1 + margin)
    y1 = min(H - 1, y1 + margin)
    return int(x0), int(y0), int(x1), int(y1)

def _sample_points(coords_yx: np.ndarray, k: int, rng: np.random.RandomState) -> np.ndarray:
    """coords_yx: Nx2 (y,x). Return up to k rows without replacement."""
    if coords_yx.size == 0 or k <= 0:
        return np.empty((0, 2), dtype=int)
    if coords_yx.shape[0] <= k:
        idx = np.arange(coords_yx.shape[0])
    else:
        idx = rng.choice(coords_yx.shape[0], size=k, replace=False)
    return coords_yx[idx]

# ----------------------- main logic -------------------
def build_slice_prompts(input_root: str):
    """
    Scan splits (train/ val/ test) under input_root.
    For each patient and each positive slice:
      - Create one slice-level prompt (box + points) per slice.
      - Write one JSONL per split: <split>/prompts.jsonl
    """
    root = Path(input_root)
    for split in ["train", "val", "test"]:
        split_dir = root / split
        if not split_dir.exists():
            continue

        out_jsonl = split_dir / "prompts.jsonl"
        # Overwrite file if exists (fresh build); if you prefer append, change "w" -> "a"
        f_out = open(out_jsonl, "w", encoding="utf-8")
        num_records = 0

        # Walk patients (expect structure: <split>/<patient_id>/slices/{imgs,mask})
        for patient_dir in sorted([p for p in split_dir.iterdir() if p.is_dir()]):
            if (patient_dir / "slices" / "imgs").exists() and (patient_dir / "slices" / "mask").exists():
                pid = patient_dir.name
                imgs_dir = patient_dir / "slices" / "imgs"
                msk_dir  = patient_dir / "slices" / "mask"

                # Enumerate available masks by file name pattern: slice_XXXX.npy
                mask_files = sorted(msk_dir.glob("slice_*.npy"))
                # print(f"[INFO] Processing {pid}: found {len(mask_files)} mask slices")
                for mpath in mask_files:
                    # Slice index from file name
                    try:
                        z = int(mpath.stem.split("_")[-1])
                    except Exception:
                        continue

                    msk = np.load(mpath).astype(bool)  # (H,W)
                    if not msk.any():
                        # Only produce prompts for foreground slices (per requirement)
                        continue

                    H, W = msk.shape
                    rng = _rng_for(pid, z, SEED)

                    # Random margin in [6,10]
                    margin = int(rng.randint(MARGIN_MIN, MARGIN_MAX + 1))
                    x0, y0, x1, y1 = _bbox_from_mask(msk, margin)

                    # Positive points: 2-4 from interior (avoid boundary by 1-px erosion-ish)
                    # Simple interior: pixels that remain 1 after removing any immediate background neighbors
                    dil1 = _dilate_bool(msk, 1)
                    boundary = dil1 & (~msk)   # background ring
                    interior = msk & (~_dilate_bool(boundary, 1))  # shrink by ~1px
                    pos_pool = np.argwhere(interior) if interior.any() else np.argwhere(msk)

                    k_pos = int(rng.randint(K_POS_MIN, K_POS_MAX + 1))
                    pos_pts_yx = _sample_points(pos_pool, k_pos, rng)

                    # Negative-near: ring around mask within NEAR_RADIUS
                    dil = _dilate_bool(msk, NEAR_RADIUS)
                    near_ring = dil & (~msk)
                    near_pool = np.argwhere(near_ring)
                    neg_near_yx = _sample_points(near_pool, K_NEG_NEAR, rng)

                    # Negative-far: background far from the near ring
                    far_bg = (~dil)
                    far_pool = np.argwhere(far_bg)
                    neg_far_yx = _sample_points(far_pool, K_NEG_FAR, rng)

                    # Merge & ensure uniqueness (and avoid collisions with positives)
                    # Convert to (x,y) because SAM expects [x,y]
                    def yx_to_xy(arr):
                        return np.flip(arr, axis=1) if arr.size else arr.reshape(0,2)

                    pos_xy = yx_to_xy(pos_pts_yx).tolist()
                    neg_xy = yx_to_xy(np.vstack([neg_near_yx, neg_far_yx])).tolist()

                    # Build labels: 1 for pos, 0 for neg
                    point_coords = pos_xy + neg_xy
                    point_labels = [1] * len(pos_xy) + [0] * len(neg_xy)

                    # Input image path & GT mask path (union mask for the slice)
                    img_path = imgs_dir / f"slice_{z:04d}.npy"
                    gt_mask_path = mpath  # union mask of the slice

                    record = {
                        "patient_id": pid,
                        "slice_idx": z,
                        "image_path": str(img_path.as_posix()),
                        "gt_mask_path": str(gt_mask_path.as_posix()),
                        "prompt_type": "box_points",
                        "box": [int(x0), int(y0), int(x1), int(y1)],
                        "point_coords": point_coords,     # [[x,y], ...]
                        "point_labels": point_labels,     # [1,1,0,0,...]
                        "height": int(H),
                        "width": int(W),
                        "seed": SEED,
                    }

                    f_out.write(json.dumps(record) + "\n")
                    num_records += 1

        f_out.close()
        print(f"[OK] Wrote {num_records} prompts -> {out_jsonl}")

if __name__ == "__main__":
    input_root = "/Users/chautuankien/Library/Mobile Documents/com~apple~CloudDocs/Projects/Study/Projects/medical_dataset/NSCLC-Radiomics/manifest-1603198545583/test_splits"
    build_slice_prompts(input_root)