import json
import numpy as np
import tensorflow as tf

IMG_ENCODER_SIZE = 1024     # input size encoder (SAM thường 1024)
MAX_POINTS = 8              # cố định độ dài vector điểm cho batching
POINT_PAD_VALUE = -1.0      # giá trị pad cho coords; label pad = -1 (ignore)

def _parse_json_line(line):
    """Parse JSON line -> dict TensorFlow (strings, lists -> tensors)."""
    rec = json.loads(line.decode("utf-8"))
    # convert lists to np arrays for tf.numpy_function outputs
    box = np.array(rec["box"], dtype=np.float32)                    # [x0,y0,x1,y1] px
    pts = np.array(rec["point_coords"], dtype=np.float32)           # [N,2] (x,y) px
    lbl = np.array(rec["point_labels"], dtype=np.int32)             # [N]
    H, W = int(rec["height"]), int(rec["width"])
    return (rec["image_path"], rec["gt_mask_path"], box, pts, lbl, H, W)

def _py_parse_json_line(line):
    img_path, msk_path, box, pts, lbl, H, W = tf.numpy_function(
        _parse_json_line, [line], Tout=[tf.string, tf.string, tf.float32, tf.float32, tf.int32, tf.int64, tf.int64]
    )
    # set shapes for static typing
    box.set_shape([4])
    pts.set_shape([None, 2])
    lbl.set_shape([None])
    return {
        "image_path": img_path,
        "gt_mask_path": msk_path,
        "box": box,
        "point_coords": pts,
        "point_labels": lbl,
        "height": H,
        "width": W,
    }

def _load_npy(path):
    """Load .npy (float32 for image [0,1]; uint8 for mask) via numpy in tf graph."""
    def _np_load(p):
        arr = np.load(p.decode("utf-8")).astype(np.float32)
        return arr
    arr = tf.numpy_function(_np_load, [path], tf.float32)
    return arr

def _preprocess_sample(sample):
    """
    - Load image (H,W) [0,1] float32, mask (H,W) {0,1}
    - Resize to IMG_ENCODER_SIZE (bilinear for img, nearest for mask)
    - Scale/normalize box & points to resized coords
    - Pad/Crop points to MAX_POINTS
    """
    img = _load_npy(sample["image_path"])     # (H,W) float32 [0,1]
    msk = _load_npy(sample["gt_mask_path"])   # (H,W) uint8/float
    img = tf.ensure_shape(img, [None, None])
    msk = tf.ensure_shape(msk, [None, None])

    img = tf.cast(img, tf.float32)
    msk = tf.cast(msk > 0.5, tf.float32)

    H = tf.cast(sample["height"], tf.float32)
    W = tf.cast(sample["width"],  tf.float32)

    # Expand dims to (H,W,1) for resizing
    img3 = tf.expand_dims(img, axis=-1)
    msk3 = tf.expand_dims(msk, axis=-1)

    # Resize to encoder size, preserving aspect ratio or force square?
    # SAM encoder expects square 1024x1024; we will *letterbox* or *stretch*.
    # Easiest: stretch (distort slightly). If bạn muốn letterbox, thêm padding logic.
    img_resz = tf.image.resize(img3, [IMG_ENCODER_SIZE, IMG_ENCODER_SIZE], method="bilinear")
    msk_resz = tf.image.resize(msk3, [IMG_ENCODER_SIZE, IMG_ENCODER_SIZE], method="nearest")

    img_resz = tf.squeeze(img_resz, axis=-1)        # (S,S)
    img_resz = tf.expand_dims(img_resz, axis=-1)    # (S,S,1)
    img_resz = tf.repeat(img_resz, 3, axis=-1)      # (S,S,3)
    msk_resz = tf.squeeze(msk_resz, axis=-1)        # (S,S)
    msk_resz = tf.expand_dims(msk_resz, axis=-1)    # (S,S,1)

    # Scale factor from original px -> resized px (stretch both axes independently)
    sx = tf.cast(IMG_ENCODER_SIZE, tf.float32) / W
    sy = tf.cast(IMG_ENCODER_SIZE, tf.float32) / H

    # Scale box [x0,y0,x1,y1]
    box_xyxy = sample["box"] * tf.stack([sx, sy, sx, sy])                   # (4,)
    x0, y0, x1, y1 = box_xyxy[0], box_xyxy[1], box_xyxy[2], box_xyxy[3]
    box = tf.stack([ [x0, y0], [x1, y1] ], axis=0)                          # (2,2)
    box = tf.expand_dims(box, axis=0)                                       # (1,2,2)
    box = tf.cast(box, tf.float32)

    # Points: [N,2] (x,y)
    pts = sample["point_coords"]
    lbl = sample["point_labels"]

    pts_scaled = tf.stack([pts[:,0] * sx, pts[:,1] * sy], axis=1)

    # Pad/Crop to MAX_POINTS
    n = tf.shape(pts_scaled)[0]
    k = tf.minimum(n, MAX_POINTS)

    pts_scaled = pts_scaled[:k]
    lbl = lbl[:k]

    # padding
    pad_pts = tf.maximum(0, MAX_POINTS - k)
    pts_pad = tf.fill([pad_pts, 2], tf.cast(POINT_PAD_VALUE, tf.float32))
    lbl_pad = tf.fill([pad_pts], tf.cast(-1, tf.int32))  # -1 as ignore index

    pts_fixed = tf.concat([pts_scaled, pts_pad], axis=0)       # (MAX_POINTS,2)
    lbl_fixed = tf.concat([lbl, lbl_pad], axis=0)              # (MAX_POINTS,)

    # Không dùng "mask prompt" khi train -> placeholder shape (0,256,256,1) (bắt buộc khi gọi model() trực tiếp trong train)
    empty_mask_prompt = tf.zeros([0, IMG_ENCODER_SIZE, IMG_ENCODER_SIZE, 1], tf.float32)  # (0,1024,1024,1)

    # Package model inputs/targets
    features = {
        "images": tf.ensure_shape(img_resz, [IMG_ENCODER_SIZE, IMG_ENCODER_SIZE, 3]),    # (S,S,3)
        "points": tf.ensure_shape(pts_fixed, [MAX_POINTS, 2]),                          # (P,2)
        "labels": tf.ensure_shape(lbl_fixed, [MAX_POINTS]),                             # (P,)
        "boxes": tf.ensure_shape(box, [1, 2, 2]),                                       # (1,2,2)
        "masks": empty_mask_prompt,                                                     # (0,S,S,1)
    }
    targets = tf.ensure_shape(msk_resz, [IMG_ENCODER_SIZE, IMG_ENCODER_SIZE, 1])   # (S,S,1)
    return features, targets

def make_dataset(prompts_jsonl_path, batch_size=4, shuffle=True, cache=False):
    ds = tf.data.TextLineDataset(prompts_jsonl_path)
    if shuffle:
        ds = ds.shuffle(10000, reshuffle_each_iteration=True)
    ds = ds.map(_py_parse_json_line, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(_preprocess_sample, num_parallel_calls=tf.data.AUTOTUNE)
    if cache:
        ds = ds.cache()
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds