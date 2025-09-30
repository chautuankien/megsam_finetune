import cv2
import numpy as np
import os
import pandas as pd
from tqdm import tqdm

from sklearn.model_selection import train_test_split

# ===== Config =====
CSV_PATH = "src/preprocess/cvc_splits.csv"
TARGET_W, TARGET_H = 256, 192   # (W, H), giữ 4:3 
SAVE_DIR = "data/cvc/"
os.makedirs(SAVE_DIR, exist_ok=True)

def preprocess_one(img_path: str, mask_path: str, tw=TARGET_W, th=TARGET_H):
    """Đọc PNG, BGR->RGB, resize (ảnh: bilinear / mask: nearest), 
       chuẩn hóa ảnh [0,1], nhị phân hóa mask sau resize."""
    # ẢNH
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0

    # MASK
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Cannot read mask: {mask_path}")
    mask = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)
    mask = (mask > 0).astype(np.uint8)  # {0,1}

    return img, mask

def build_split_arrays(df_split: pd.DataFrame):
    """Trả về X, Y đã stack: 
       X: (N, H, W, 3) float32 [0,1], 
       Y: (N, H, W) uint8 {0,1}."""
    imgs, masks = [], []
    for _, row in tqdm(df_split.iterrows(), total=len(df_split), desc="Building arrays"):
        img, msk = preprocess_one(row["img_path"], row["mask_path"])
        imgs.append(img)
        masks.append(msk)
    X = np.stack(imgs).astype(np.float32)        # (N, H, W, 3)
    Y = np.stack(masks).astype(np.uint8)         # (N, H, W) với {0,1}
    # Nếu model cần channel cho mask, mở dòng sau:
    Y = np.expand_dims(Y, axis=-1)             # (N, H, W, 1)
    return X, Y

def save_npy(X, Y, prefix: str):
    np.save(os.path.join(SAVE_DIR, f"{prefix}_imgs.npy"), X)
    np.save(os.path.join(SAVE_DIR, f"{prefix}_masks.npy"), Y)

def main():
    df = pd.read_csv(CSV_PATH)
    # Kiểm tra cột cần thiết
    required_cols = {"img_path", "mask_path", "split"}
    assert required_cols.issubset(df.columns), f"CSV missing columns: {required_cols - set(df.columns)}"

    # Làm gọn đường dẫn & sort để ổn định
    for c in ["img_path", "mask_path", "split"]:
        df[c] = df[c].astype(str)
    df = df.sort_values("img_path").reset_index(drop=True)

    # Tách splits
    df_train = df[df["split"] == "train"]
    df_val   = df[df["split"] == "val"]
    df_test  = df[df["split"] == "test"]

    # Build & save
    print(f"[Train] {len(df_train)} samples")
    X_tr, Y_tr = build_split_arrays(df_train)
    save_npy(X_tr, Y_tr, "train")

    print(f"[Val]   {len(df_val)} samples")
    X_va, Y_va = build_split_arrays(df_val)
    save_npy(X_va, Y_va, "val")

    print(f"[Test]  {len(df_test)} samples")
    X_te, Y_te = build_split_arrays(df_test)
    save_npy(X_te, Y_te, "test")

        # Báo cáo nhanh
    def stats(Y, name):
        fg = Y.sum()
        tot = Y.size
        print(f"{name}: shape={Y.shape}, fg_ratio={fg/tot:.4f}")
    stats(X_tr, "X_train")
    stats(X_va, "X_val")
    stats(X_te, "X_test")
    
    stats(Y_tr, "Y_train")
    stats(Y_va, "Y_val")
    stats(Y_te, "Y_test")

if __name__ == "__main__":
    main()
