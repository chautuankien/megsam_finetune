import os
from typing import Optional, Tuple, List
import time
import io

import timeit
import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import ops
import keras_hub
import tensorflow as tf

import gradio as gr
from PIL import Image, ImageDraw

os.environ["KERAS_BACKEND"] = "tensorflow"

# ===== Device selection =====
# Allowed values: "auto", "gpu", "cpu"
PREFERRED_DEVICE = os.environ.get("SAM_DEVICE", "auto").lower()

def pick_tf_device(preferred: str = "auto") -> str:
    """Return a TensorFlow device string: '/GPU:0' or '/CPU:0'."""
    gpus = tf.config.list_physical_devices("GPU")
    try:
        # bật memory growth để tránh chiếm full VRAM/Metal RAM
        for g in gpus:
            tf.config.experimental.set_memory_growth(g, True)
    except Exception:
        pass

    if preferred in ("gpu", "mps", "metal"):  # 'mps/metal' => GPU trong TF
        return "/GPU:0" if gpus else "/CPU:0"
    if preferred == "cpu":
        return "/CPU:0"
    # auto
    return "/GPU:0" if gpus else "/CPU:0"

DEVICE = pick_tf_device(PREFERRED_DEVICE)
print(f"[SAM] Using device: {DEVICE} (preferred={PREFERRED_DEVICE})")

# ===== User config =====
PRESET = "sam_base_sa1b"
IMG_SIZE = 1024         # SAM expects 1024×1024 inputs
DEFAULT_THRESH = 0.5    # default mask threshold (prob>0.5)

# Default weights path — change to your fine‑tuned weights if available
WEIGHTS_PATH = os.path.join("checkpoints", "sam_med_best.weights.h5")

# ===== Model wrapper & preprocessing =====
class SAMForInference(keras.Model):
    """Wrapper that exposes only **mask logits** from KerasHub SAMImageSegmenter.
    The underlying SAM returns a dict; we just return outs["masks"].
    Output shape: (B, 4, 256, 256) — 4 proposal logits at 256×256.
    """
    def __init__(self, sam_model: keras_hub.models.SAMImageSegmenter):
        super().__init__()
        self.sam = sam_model

    def call(self, inputs, training=False):
        outs = self.sam(inputs, training=training)
        return {
            "masks": outs["masks"],      # Shape: (B, 4, 256, 256)
            "iou_pred": outs["iou_pred"] # Shape: (B, 4) - IoU predictions for 4 masks
        }

def build_model(weights_path: Optional[str] = None):
    """Build SAM model + preprocessor and warm‑up on the selected device.
    Returns (sam_base, infer_model, preproc, status_msg).
    """
    try:
        with tf.device(DEVICE):
            # 1) Load preset SAM
            sam = keras_hub.models.SAMImageSegmenter.from_preset(PRESET)

            # 2) Trainable flags (kept for parity with your fine‑tuning config)
            sam.backbone.image_encoder.trainable = False
            sam.backbone.prompt_encoder.trainable = False
            sam.backbone.mask_decoder.trainable = True

            # 3) Wrap to expose only mask logits
            infer_model = SAMForInference(sam)

            ## 4) Preprocessor (handles resize/normalize to 1024)
            preproc = keras_hub.models.SAMImageSegmenterPreprocessor.from_preset(
                PRESET, resize_output_mask=True
            )

            # 5) Warm‑up forward pass (build variables on the chosen device)
            # NOTE: Keep batch dims for every prompt input!
            dummy_img = tf.zeros([1, IMG_SIZE, IMG_SIZE, 3], tf.float32)
            dummy_inputs = {
                "images": dummy_img,                            # (1,1024,1024,3)
                "points": tf.zeros([1, 0, 2], tf.float32),      # no point prompts
                "labels": tf.zeros([1, 0], tf.float32),         # empty labels
                "boxes": tf.zeros([1, 1, 2, 2], tf.float32),    # one dummy box
                "masks": tf.zeros([1, 0, 256, 256, 1], tf.float32),
            }
            _ = infer_model(dummy_inputs, training=False)

            # 6) Load fine‑tuned weights if available
            msg = ""
            if weights_path and os.path.exists(weights_path):
                try:
                    infer_model.load_weights(weights_path)
                    msg = f"✓ Loaded fine-tuned weights: {os.path.basename(weights_path)}"
                except Exception as e:
                    msg = f"⚠️ Failed to load weights: {str(e)}"
            else:
                msg = f"⚠️ Using base SAM weights (no fine-tuned weights found at {weights_path})"

            return sam, infer_model, preproc, msg
    
    except Exception as e:
        # If anything fails during build, return a clear message
        return None, None, None, f"❌ Model loading failed: {str(e)}"
    
def scale_box_to_1024(box_xyxy: Tuple[int, int, int, int], H: int, W: int):
    """Scale XYXY box from original (H,W) to 1024×1024 space used by SAM.
    Returns scaled (x1, y1, x2, y2) in float.
    """
    x1, y1, x2, y2 = box_xyxy
    sx, sy = IMG_SIZE / float(W), IMG_SIZE / float(H)
    x1_, y1_ = x1 * sx, y1 * sy
    x2_, y2_ = x2 * sx, y2 * sy
    return x1_, y1_, x2_, y2_

def overlay_mask(rgb: np.ndarray, mask_u8: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a red overlay where mask==255 to visualize segmentation.
    - rgb: uint8 image H×W×3
    - mask_u8: uint8 mask H×W in {0,255}
    - alpha: overlay strength (0..1)
    """
    color = np.zeros_like(rgb)
    color[..., 0] = 255  # red overlay
    m = (mask_u8 > 127)[..., None]  # threshold at 127
    return (rgb * (1 - alpha) + color * alpha * m).astype(np.uint8)

def run_medsam_on_box(infer_model, preproc, img_rgb_uint8: np.ndarray, 
                      box_xyxy: Tuple[int, int, int, int], thresh: float = 0.5):
    """Core inference for a **single box prompt**.

    Steps:
    1) Preprocess image to 1024×1024 using KerasHub preprocessor.
    2) Convert XYXY box to SAM box format [[ymin,xmin],[ymax,xmax]] and add batch.
    3) (Optional) A single FG point at the box center to stabilize decoding.
    4) Forward pass → 4 logits at 256×256 → best‑of‑4 → resize to original.
    5) Sigmoid → probability, then threshold → binary mask {0,255}.

    Returns:
    overlay_rgb: H×W×3 uint8 (overlay visualization)
    prob_float: H×W float32 probability map (0..1)
    mask_u8: H×W uint8 binary mask {0,255}
    iou_scores: list of 4 IoU prediction scores
    best_iou: float, highest IoU score among 4 proposals
    """
    H, W = img_rgb_uint8.shape[:2]

    # 1) Preprocess image to 1024×1024
    img_tf = tf.convert_to_tensor(img_rgb_uint8.astype(np.float32))  # Ensure float32
    data = preproc({"images": img_tf})
    img_1024 = data["images"]  # (1024,1024,3)

    # 2) Box → SAM format (with batch dims)
    x1, y1, x2, y2 = scale_box_to_1024(box_xyxy, H, W)
    ymin, xmin = float(min(y1, y2)), float(min(x1, x2))
    ymax, xmax = float(max(y1, y2)), float(max(x1, x2))
    
    # SAM box format: [[ymin,xmin],[ymax,xmax]] with shape (1,1,2,2)
    boxes = tf.constant([[[[ymin, xmin], [ymax, xmax]]]], tf.float32)

    # 3) Optional center point (foreground) to guide mask decoder
    center_y, center_x = (ymin + ymax) / 2, (xmin + xmax) / 2
    points = tf.constant([[[center_y, center_x]]], tf.float32)  # (1,1,2)
    labels = tf.constant([[1.0]], tf.float32)  # (1,1) - foreground point
    
    # Empty mask prompt
    masks_in = tf.zeros([1, 0, 256, 256, 1], tf.float32)

    # Batch inputs
    batched_inputs = {
        "images": img_1024[tf.newaxis, ...],    # (1,1024,1024,3)
        "points": points,                       # (1,1,2)
        "labels": labels,                       # (1,1)  
        "boxes": boxes,                         # (1,1,2,2)
        "masks": masks_in,                      # (1,0,256,256,1)
    }

    # 4) Run forward → 4 proposal logits → choose best‑of‑4
    outputs = infer_model(batched_inputs, training=False)   
    logits4 = outputs["masks"]                              # (1,4,256,256)
    iou_pred4 = outputs["iou_pred"]                         # (1,4)

    # Extract IoU scores and find best mask based on IoU
    iou_scores = iou_pred4[0].numpy().tolist()  # Convert to list of 4 floats
    best_mask_idx = tf.argmax(iou_pred4[0])     # Index of highest IoU
    best_iou = float(iou_scores[best_mask_idx])

    # Use best mask instead of max logits
    logits_best = logits4[0, best_mask_idx, ...]  # (256,256)
    
    # Resize to original image size and apply sigmoid
    logits_resized = tf.image.resize(
        logits_best[..., tf.newaxis], (H, W), method="bilinear"
    )[..., 0]  # (H,W)
    prob_float = tf.nn.sigmoid(logits_resized).numpy().astype(np.float32)
    
    # 5) Threshold → binary mask {0,255}
    mask_binary = (prob_float > thresh).astype(np.uint8) * 255
    
    # Create overlay
    overlay = overlay_mask(img_rgb_uint8, mask_binary)
    
    return overlay, prob_float, mask_binary, iou_scores, best_iou

# ===== Gradio helpers =====
# The UI collects exactly two clicks on the image: TL then BR.
# We keep a small state list `clicks_state` to remember those two points.
def draw_rect_preview(img: np.ndarray, p1: Tuple[int,int], p2: Tuple[int,int]) -> np.ndarray:
    """Draw a green rectangle on a copy of the image to preview the box.
    Used after each click.
    """
    # If the input image is None, return None (nothing to draw)
    if img is None:
        return None
    # If either corner point is missing, return the original image (no box to draw)
    if p1 is None or p2 is None:
        return img

    # Unpack the coordinates of the two corners
    x1, y1 = p1
    x2, y2 = p2
    # Make a copy of the image and convert it to a PIL Image for drawing
    tmp = Image.fromarray(img.copy())
    # Create a drawing context
    draw = ImageDraw.Draw(tmp)
    # Draw a rectangle with green outline (RGB: 0,255,0) and width 3
    draw.rectangle([x1, y1, x2, y2], outline=(0,255,0), width=3)
    # Convert the PIL Image back to a NumPy array and return
    return np.array(tmp)

def on_image_click(img: np.ndarray, clicks: List[Tuple[int,int]], evt: gr.SelectData):
    """Handle click on the input image.
    EXPECTATION:
    - 1st click sets **Top‑Left** (TL)
    - 2nd click sets **Bottom‑Right** (BR)
    - 3rd click resets and becomes new TL (so you can quickly redraw)
    """
    if img is None:
        return None, clicks, "Upload an image first."
    
    # Extract (x,y) from gradio SelectData. Some versions expose evt.x/evt.y,
    # others use evt.index=(x,y). Below we handle both. 
    x, y = int(evt.index[0]), int(evt.index[1])
    
    # Initialize or reset clicks
    if clicks is None:
        clicks = []
    if len(clicks) >= 2:
        clicks = []  # Reset after 2 clicks
    
    clicks.append((x, y))
    
    # Update preview
    p1 = clicks[0] if len(clicks) >= 1 else None  
    p2 = clicks[1] if len(clicks) >= 2 else None
    preview = draw_rect_preview(img, p1, p2)
    
    # Update message
    if len(clicks) == 1:
        msg = f"Top-left set: ({x},{y}). Click bottom-right corner."
    else:
        msg = f"Box complete: TL={p1}, BR={p2}. Ready to segment!"
    
    return preview, clicks, msg

def on_reset_clicks(img: np.ndarray):
    """Clear existing box selection and restore original preview image."""
    return img, [], "Box cleared. Click top-left then bottom-right."

def on_segment(img: np.ndarray, clicks: List[Tuple[int,int]], thresh: float, 
               weights_file: Optional[gr.File]):
    """Trigger segmentation when user clicks the button.
    Also (optionally) load uploaded weights for this and subsequent runs.
    """
    global _sam, _infer_model, _preproc
    
    if img is None:
        return None, None, "Please upload an image.", "", ""
    if clicks is None or len(clicks) < 2:
        return None, None, "Please set a box: click top-left then bottom-right.", "", ""

    # Optionally load new weights from uploaded file
    status_msg = ""
    if weights_file is not None:
        try:
            _infer_model.load_weights(weights_file.name)
            status_msg = f"✓ Loaded weights: {os.path.basename(weights_file.name)}"
        except Exception as e:
            status_msg = f"⚠️ Failed to load uploaded weights: {str(e)}"

    # Sanitize box coordinates in TL‑BR order
    (x1, y1), (x2, y2) = clicks[0], clicks[1]
    x1, y1 = int(min(x1, x2)), int(min(y1, y2))
    x2, y2 = int(max(x1, x2)), int(max(y1, y2))

    try:
        # Run inference
        t0 = time.time()
        overlay, prob_map, mask, iou_scores, best_iou = run_medsam_on_box(
            _infer_model, _preproc, img, (x1, y1, x2, y2), thresh
        )
        dt = time.time() - t0

        # Save mask to a temp file so that Gradio can serve it reliably
        mask_pil = Image.fromarray(mask)
        temp_path = f"/tmp/mask_{int(time.time())}.png"
        mask_pil.save(temp_path)

        # Format IoU information
        iou_info = f"IoU Predictions: {[f'{score:.3f}' for score in iou_scores]}\nBest IoU: {best_iou:.3f}"

        final_msg = f"✓ Segmentation complete in {dt*1000:.1f}ms. {status_msg}".strip()
        box_info = f"Box: TL=({x1},{y1}), BR=({x2},{y2}), Size={x2-x1}×{y2-y1}"

        return overlay, temp_path, final_msg, box_info, iou_info

    except Exception as e:
        return None, None, f"❌ Segmentation failed: {str(e)}", "", ""
    
# ===== Build model once (global) =====
print("Loading SAM model...")
_sam, _infer_model, _preproc, _init_msg = build_model(WEIGHTS_PATH)
print(_init_msg)

if _infer_model is None:
    print("❌ Model loading failed! Check your setup.")
else:
    print("✓ Model ready for inference")

# ===== Gradio Interface =====
with gr.Blocks(title="MedSAM Inference - Box Prompt", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🏥 MedSAM Inference - Box Prompt Interface
    
    **Instructions:**
    1. Upload a medical image
    2. Click **top-left** corner of region of interest  
    3. Click **bottom-right** corner to complete bounding box
    4. Adjust threshold if needed
    5. Click **Segment** to run inference
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(
                type="numpy", 
                label="📁 Upload Medical Image", 
                interactive=True
            )
            
            status_display = gr.Markdown(_init_msg)
            
            with gr.Row():
                btn_reset = gr.Button("🗑️ Clear Box", variant="secondary")
                
            box_info_display = gr.Textbox(
                label="📐 Box Information", 
                value="Click top-left then bottom-right corners.",
                interactive=False
            )
            
            threshold_slider = gr.Slider(
                minimum=0.0, 
                maximum=1.0, 
                value=DEFAULT_THRESH, 
                step=0.01,
                label="🎯 Segmentation Threshold"
            )
            
            weights_upload = gr.File(
                label="⚙️ (Optional) Upload Custom Weights",
                file_types=[".h5", ".weights", ".ckpt"],
                interactive=True
            )
            
            btn_segment = gr.Button("🔍 Run Segmentation", variant="primary")
            
        with gr.Column(scale=1):
            preview_display = gr.Image(
                type="numpy", 
                label="👀 Preview (with bounding box)"
            )
            
            result_display = gr.Image(
                type="numpy", 
                label="✨ Segmentation Result"
            )

            iou_display = gr.Textbox(
                label="📊 IoU Predictions",
                value="",
                interactive=False,
                lines=3
            )
            
            mask_download = gr.File(
                label="💾 Download Binary Mask (PNG)"
            )

    # State to track clicks
    clicks_state = gr.State([])

    # Event handlers
    img_input.select(
        fn=on_image_click,
        inputs=[img_input, clicks_state],
        outputs=[preview_display, clicks_state, box_info_display]
    )
    
    btn_reset.click(
        fn=on_reset_clicks,
        inputs=[img_input],
        outputs=[preview_display, clicks_state, box_info_display]
    )
    
    btn_segment.click(
        fn=on_segment,
        inputs=[img_input, clicks_state, threshold_slider, weights_upload],
        outputs=[result_display, mask_download, status_display, box_info_display, iou_display]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, debug=True, allowed_paths=["/tmp"])