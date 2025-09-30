import os
import tensorflow as tf
import keras
from keras import ops
import keras_hub

from megsam_finetune.build_dataset import make_dataset

os.environ["KERAS_BACKEND"] = "tensorflow"

class SAMForTraining(keras.Model):
    def __init__(self, sam_model):
        super().__init__()
        self.sam = sam_model

    def call(self, inputs, training=False):
        # self.sam(...) trả về dict; ta chỉ lấy mask logits cho loss
        outs = self.sam(inputs, training=training)
        return outs["masks"]  # shape: (B, 4, 256, 256) – 4 candidate masks

def build_model():
    # Tải preset SAM
    base = keras_hub.models.SAMImageSegmenter.from_preset("sam_base_sa1b")
    # Đóng băng encoder; chỉ train mask decoder
    base.backbone.image_encoder.trainable = False
    base.backbone.prompt_encoder.trainable = False
    base.backbone.mask_decoder.trainable = True
    # Wrapper để trả logits masks
    train_model = SAMForTraining(base)
    return train_model

# Loss: BCE + Dice
def bce_dice_loss(y_true, y_pred):
    # y_pred_logits_256x4 shape: (B, 4, 256, 256) từ outputs["masks"]
    y_pred_best = y_pred[:, 0, ...]                      # (B,256,256)
    y_pred_best = tf.image.resize(y_pred_best[..., None], (1024,1024), method="bilinear")[..., 0]
    y_pred = tf.nn.sigmoid(y_pred_best)                               # (B,1024,1024)

    # BCE
    bce = tf.keras.losses.binary_crossentropy(y_true[..., 0], y_pred)

    # Dice (1 - DiceCoef)
    eps = tf.constant(1e-6, y_pred.dtype)
    inter = tf.reduce_sum(y_true[..., 0]*y_pred, axis=[1,2])
    denom = tf.reduce_sum(y_true[..., 0], axis=[1,2]) + tf.reduce_sum(y_pred, axis=[1,2])
    dice = 1.0 - (2.0*inter + eps)/(denom + eps)

    return tf.reduce_mean(bce) + tf.reduce_mean(dice)

# Metric: Dice Coefficient
def dice_coef_metric(y_true, y_pred):
    y_pred_best = y_pred[:, 0, ...]
    y_pred = tf.nn.sigmoid(
        tf.image.resize(y_pred_best[..., None], (1024,1024), method="bilinear")[..., 0]
    )
    y_bin = tf.cast(y_pred > 0.5, y_pred.dtype)
    inter = tf.reduce_sum(y_bin * y_true[..., 0], axis=[1,2])
    denom = tf.reduce_sum(y_bin, axis=[1,2]) + tf.reduce_sum(y_true[..., 0], axis=[1,2])
    return tf.reduce_mean((2*inter + 1e-6)/(denom + 1e-6))

def count_jsonl_lines(p):
    with open(p, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)

def main():
    # Cấu hình
    batch_size = 4
    epochs = 3
    learning_rate = 1e-4

    # Đường dẫn dữ liệu
    train_jsonl = "inputs/preprocess/nsclc/train/prompts.jsonl"
    val_jsonl = "inputs/preprocess/nsclc/val/prompts.jsonl"

    train_lines = count_jsonl_lines(train_jsonl)
    val_lines   = count_jsonl_lines(val_jsonl)
    print("train samples:", train_lines)
    print("val samples:",   val_lines)

    # Tạo datasets
    train_ds = make_dataset(train_jsonl, batch_size=batch_size, shuffle=True, cache=True).repeat()
    val_ds = make_dataset(val_jsonl, batch_size=batch_size, shuffle=False, cache=True).repeat()

    # calculate steps per epoch
    steps_per_epoch = train_lines // batch_size
    validation_steps = val_lines // batch_size
    print("steps_per_epoch:", steps_per_epoch)
    print("validation_steps:", validation_steps)

    # Xây dựng model
    model = build_model()
    print(model.sam.summary())

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss=bce_dice_loss,
                  metrics=[dice_coef_metric])

    # Huấn luyện
    model.fit(train_ds,
            steps_per_epoch=steps_per_epoch,
            validation_data=val_ds,
            validation_steps=validation_steps,
            epochs=epochs,
            verbose=1)

    # Lưu model đã huấn luyện
    # model.save("outputs/models/sam_nsclc_finetuned.keras")

if __name__ == "__main__":
    main()