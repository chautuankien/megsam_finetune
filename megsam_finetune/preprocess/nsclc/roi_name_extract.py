import pandas as pd
import json

# Read file index.csv
index_df = pd.read_csv('outputs/preprocess/nsclc/index.csv')

# Dictionary to collect roi_names per patient_id
roi_dict = {}
for _, row in index_df.iterrows():
    patient_id = row['patient_id']
    rtstruct_reports = json.loads(row['rtstruct_reports'])
    roi_names = []
    for rt in rtstruct_reports:
        roi_names.extend(rt.get('roi_names', []))
    # Remove duplicates and sort for consistency
    roi_names = sorted(set(roi_names))
    roi_dict[patient_id] = roi_names

# Write to CSV file, each patient_id in one row, roi_name as a joined string
rows = [
    {'patient_id': pid, 'roi_name': ';'.join(names)}
    for pid, names in roi_dict.items()
]
roi_df = pd.DataFrame(rows)
roi_df.to_csv('outputs/preprocess/nsclc/roi_name_extract.csv', index=False)
print(f"[OK] Wrote roi_name_extract.csv with {len(roi_df)} rows.")
