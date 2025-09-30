# Script to split dataset into train/val/test folders based on cvc_splits.csv
import os
import csv
import shutil

# Root directory path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, 'cvc_splits.csv')

# Output directory
OUTPUT_DIR = os.path.join(BASE_DIR, 'cvc_split')

splits = ['train', 'val', 'test']
subfolders = ['Original', 'Ground Truth']

# Create output directory structure
for split in splits:
	for sub in subfolders:
		os.makedirs(os.path.join(OUTPUT_DIR, split, sub), exist_ok=True)

with open(CSV_PATH, newline='') as csvfile:
	reader = csv.DictReader(csvfile)
	for row in reader:
		split = row['split']
		if split not in splits:
			continue
		# Copy original image
		img_src = row['img_path']
		img_dst = os.path.join(OUTPUT_DIR, split, 'Original', os.path.basename(img_src))
		if os.path.exists(img_src):
			shutil.copy2(img_src, img_dst)
		else:
			print(f"Image not found: {img_src}")
		# Copy mask
		mask_src = row['mask_path']
		mask_dst = os.path.join(OUTPUT_DIR, split, 'Ground Truth', os.path.basename(mask_src))
		if os.path.exists(mask_src):
			shutil.copy2(mask_src, mask_dst)
		else:
			print(f"Mask not found: {mask_src}")
