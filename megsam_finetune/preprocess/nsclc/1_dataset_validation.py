"""
NSCLC-Radiomics Scan & Index (CT / RTSTRUCT / SEG)
--------------------------------------------------
This script scans a NSCLC-Radiomics-like folder structure and validates 5 steps:
1) Presence of CT / RTSTRUCT / SEG under expected folder patterns
2) Modality & SOPClass classification and counting
3) CT series integrity checks
4) Match SEG ↔ CT (basic header-level checks)
5) Match RTSTRUCT ↔ CT (basic header-level checks)
Finally, it summarizes per-patient results to index.csv.

"""
import os
import re
import json
import argparse
import random
import glob
import math
import csv
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Optional, Any
from tqdm import tqdm

import numpy as np
import pandas as pd
import pydicom
from pydicom.errors import InvalidDicomError

# ---------------------------
# Utility functions
# ---------------------------
def is_dicom(path: str) -> bool:
    return path.lower().endswith(".dcm")

def safe_read_header(fp: str):
    """Read only DICOM header (no pixels)."""
    try:
        ds = pydicom.dcmread(fp, stop_before_pixels=True, force=True)
        return ds, None
    except (InvalidDicomError, Exception) as e:
        return None, f"Invalid DICOM or read error: {str(e)}"

def is_dicom_path(fp: str) -> bool:
    """Cheap check by extension (we'll still try/except dcmread)."""
    return fp.lower().endswith(".dcm")

def discover_by_directory_heuristics(root: str,
                                     max_scan_per_dir: int = 5):
    """
    Discover CT / RTSTRUCT / SEG.

    Strategy:
      - Walk all folders under `root` that contain files ending with .dcm.
      - For each folder, read headers of up to `max_scan_per_dir` files.
      - Count by Modality per folder:
          * CT folder   := count(Modality=CT)       > 1
          * RTSTRUCT dir:= count(Modality=RTSTRUCT) == 1  (usually only 1 file)
          * SEG folder  := count(Modality=SEG)      == 1  (usually only 1 file)

    Returns:
      {
        "CT":       [list of CT file paths],
        "RTSTRUCT": [list of RTSTRUCT .dcm paths (likely length=1 per folder)],
        "SEG":      [list of SEG .dcm paths (likely length=1 per folder)]
      }
    Notes:
      - We treat a “CT folder” as one containing multiple CT slices; we add *all* .dcm in that
        folder whose Modality=CT to the CT output.
      - We treat a “RTSTRUCT folder” as one containing exactly one RTSTRUCT file; we add that file.
      - We treat a “SEG folder” as one containing exactly one SEG file; we add that file.
    """
    results = {"CT": [], "RTSTRUCT": [], "SEG": []}

    # 1) Walk all folders and classify by Modality counts
    # Map: dir_path -> {modality -> [files]}
    dir_mod_files = defaultdict(lambda: defaultdict(list))


    for dirpath, _, filenames in tqdm(os.walk(root), unit="folder", desc="Scanning DICOM Directories"):
        # Ignore folders with no .dcm quickly
        dcm_files = [os.path.join(dirpath, f) for f in filenames if is_dicom_path(f)]
        if not dcm_files:
            continue

        # Sample up to `max_scan_per_dir` files to decide what's inside
        sample = dcm_files if len(dcm_files) <= max_scan_per_dir else dcm_files[:max_scan_per_dir]

        for fp in sample:
            ds, err = safe_read_header(fp)
            if ds is None:
                # Skip unreadable files here; integrity will be logged later in the pipeline
                continue
            modality = getattr(ds, "Modality", "UNKNOWN")
            # Group by modality within this directory
            dir_mod_files[dirpath][modality].append(fp)

        # If we sampled fewer files than present, we may still need to collect the rest
        # for CT folders because we want ALL CT slices, not just the sample.
        # So we will do a second pass below after classification is decided.

    # 2) Decide folder roles and collect full file lists
    for dirpath, mod_map in dir_mod_files.items():
        ct_count        = len(mod_map.get("CT", []))
        rtstruct_count  = len(mod_map.get("RTSTRUCT", []))
        seg_count       = len(mod_map.get("SEG", []))

        # (A) CT folder: more than one CT slice
        if ct_count > 1:
            # collect ALL CT files in this folder
            all_dcMs = [os.path.join(dirpath, f) for f in os.listdir(dirpath) if is_dicom_path(f)]
            # filter by CT modality for the full list
            for fp in all_dcMs:
                ds, err = safe_read_header(fp)
                if ds is None:
                    continue
                if getattr(ds, "Modality", "UNKNOWN") == "CT":
                    results["CT"].append(fp)

        # (B) RTSTRUCT folder: exactly one RTSTRUCT file
        if rtstruct_count == 1:
            # The single RTSTRUCT discovered in the sample is enough (stability).
            # But to be safe, re-scan directory to find that one RTSTRUCT file for sure.
            rt_path = None
            for fp in [os.path.join(dirpath, f) for f in os.listdir(dirpath) if is_dicom_path(f)]:
                ds, err = safe_read_header(fp)
                if ds is None:
                    continue
                if getattr(ds, "Modality", "UNKNOWN") == "RTSTRUCT":
                    rt_path = fp
                    break
            if rt_path:
                results["RTSTRUCT"].append(rt_path)

        # (C) SEG folder: exactly one SEG file
        if seg_count == 1:
            # Add all SEG files from this dir (there is typically one, but we won't assume)
            for fp in [os.path.join(dirpath, f) for f in os.listdir(dirpath) if is_dicom_path(f)]:
                ds, err = safe_read_header(fp)
                if ds is None:
                    continue
                if getattr(ds, "Modality", "UNKNOWN") == "SEG":
                    # avoid duplicates if it was already captured by the glob
                    if fp not in results["SEG"]:
                        results["SEG"].append(fp)

    # Deduplicate in case of overlaps
    results["CT"]       = sorted(list(set(results["CT"])))
    results["RTSTRUCT"] = sorted(list(set(results["RTSTRUCT"])))
    results["SEG"]      = sorted(list(set(results["SEG"])))

    return results

def patient_id_from_path(path: str) -> str:
    """
    Heuristic: patient folder starts with 'LUNG1-xxx'.
    We assume path like: .../LUNG1-xxx/<something>/...
    """
    parts = path.replace("\\", "/").split("/")
    for i, p in enumerate(parts):
        if p.startswith("LUNG1-"):
            return p
    return "UNKNOWN"

def get_required_tag(ds, tag, default=None):
    """Return DICOM tag value if exists; otherwise default."""
    try:
        return getattr(ds, tag)
    except Exception:
        return default

def nearly_equal(a, b, eps=1e-5):
    return (a is None or b is None) or (abs(float(a) - float(b)) < eps)

def ipp_z_value(ds) -> float:
    """
    Return Z coordinate from ImagePositionPatient (IPP[2]) as a float.
    If IPP is missing or malformed, returns NaN.

    Notes:
    - This simplified version assumes axial stacks where sorting by IPP[2]
      is sufficient for monotonicity checks and slice ordering.
    """
    try:
        ipp = getattr(ds, "ImagePositionPatient", None)
        if ipp is None or len(ipp) < 3:
            return float("nan")
        # Ensure numeric cast (handles Decimal/str types in some DICOMs)
        return float(ipp[2])
    except Exception:
        return float("nan")

# ---------------------------
# CT series integrity checks
# ---------------------------

def analyze_ct_series(ct_file_list: List[str]) -> Dict[str, Any]:
    """
    Step 3: Validate CT series integrity.

    Returns a dict with:
      - series_uid
      - study_uid
      - frame_of_ref_uid
      - num_slices
      - unique_sop_count
      - rows, cols (consistency)
      - pixel_spacing_consistent, slice_thickness_consistent
      - has_iop
      - z_monotonic (increasing or decreasing)
      - z_outliers (indices that break monotonicity)
      - warnings (list)
    """
    info = {
        "series_uid": None,
        "study_uid": None,
        "frame_of_ref_uid": None,
        "num_slices": 0,
        "unique_sop_count": 0,
        "rows": None,
        "cols": None,
        "pixel_spacing_consistent": True,
        "slice_thickness_consistent": True,
        "has_iop": True,
        "z_monotonic": True,
        "z_outliers": [],
        "warnings": [],
        "files": ct_file_list,
    }

    headers = []
    sop_uids = set()
    rows, cols = None, None
    pixspac0, pixspac1 = None, None
    thick = None

    # Read headers
    for fp in sorted(ct_file_list):
        ds, err = safe_read_header(fp)
        if ds is None:
            info["warnings"].append(f"[CT] Bad file: {fp} ({err})")
            continue
        # Initialize key IDs
        if info["series_uid"] is None:
            info["series_uid"] = get_required_tag(ds, "SeriesInstanceUID", None)
        if info["study_uid"] is None:
            info["study_uid"] = get_required_tag(ds, "StudyInstanceUID", None)
        if info["frame_of_ref_uid"] is None:
            info["frame_of_ref_uid"] = get_required_tag(ds, "FrameOfReferenceUID", None)

        # Collect consistency fields
        r = int(get_required_tag(ds, "Rows", -1) or -1)
        c = int(get_required_tag(ds, "Columns", -1) or -1)
        ps = get_required_tag(ds, "PixelSpacing", None)
        st = get_required_tag(ds, "SliceThickness", None)
        iop = get_required_tag(ds, "ImageOrientationPatient", None)

        if rows is None: rows = r
        if cols is None: cols = c
        if rows != r or cols != c:
            info["warnings"].append(f"[CT] Rows/Cols mismatch at {fp} ({rows}x{cols} vs {r}x{c})")

        if ps is not None and len(ps) >= 2:
            p0, p1 = float(ps[0]), float(ps[1])
            if pixspac0 is None: pixspac0 = p0
            if pixspac1 is None: pixspac1 = p1
            if not nearly_equal(p0, pixspac0) or not nearly_equal(p1, pixspac1):
                info["pixel_spacing_consistent"] = False
        else:
            info["warnings"].append(f"[CT] Missing PixelSpacing at {fp}")

        if st is not None:
            st = float(st)
            if thick is None: thick = st
            if not nearly_equal(st, thick):
                info["slice_thickness_consistent"] = False
        else:
            info["warnings"].append(f"[CT] Missing SliceThickness at {fp}")

        if iop is None or len(iop) < 6:
            info["has_iop"] = False

        # Collect z-location proxy
        z = ipp_z_value(ds)
        sop = get_required_tag(ds, "SOPInstanceUID", None)
        headers.append((z, sop, fp))
        if sop is not None:
            sop_uids.add(sop)

    info["num_slices"] = len(headers)
    info["unique_sop_count"] = len(sop_uids)
    info["rows"], info["cols"] = rows, cols

    # Basic validity
    if not info["series_uid"]:
        info["warnings"].append("[CT] Missing SeriesInstanceUID")
    if info["num_slices"] < 1:
        info["warnings"].append("[CT] No slices in series")
    if info["unique_sop_count"] != info["num_slices"]:
        info["warnings"].append("[CT] Duplicate SOPInstanceUID detected")

    # Monotonic Z check
    zs = [h[0] for h in headers if isinstance(h[0], (int, float)) and not math.isnan(h[0])]
    if len(zs) >= 2:
        inc = all(zs[i] <= zs[i+1] + 1e-6 for i in range(len(zs)-1))
        dec = all(zs[i] >= zs[i+1] - 1e-6 for i in range(len(zs)-1))
        info["z_monotonic"] = bool(inc or dec)
        if not info["z_monotonic"]:
            # Find outliers (simple pass)
            out_idx = []
            for i in range(1, len(zs)-1):
                if not ( (zs[i-1] <= zs[i] <= zs[i+1]) or (zs[i-1] >= zs[i] >= zs[i+1]) ):
                    out_idx.append(i)
            info["z_outliers"] = out_idx

    return info

# ---------------------------
# SEG and RTSTRUCT matching
# ---------------------------

def extract_seg_refs(seg_fp: str) -> Dict[str, Any]:
    """
    Step 4: Extract key references from a SEG header to match against CT.
    We try to read:
      - StudyInstanceUID
      - FrameOfReferenceUID (if available)
      - Referenced SeriesInstanceUID candidates (various locations)
    """
    refs = {
        "study_uid": None,
        "frame_of_ref_uid": None,
        "ref_series_uids": set(),
        "valid_header": True,
        "errors": [],
    }
    ds, err = safe_read_header(seg_fp)
    if ds is None:
        refs["valid_header"] = False
        refs["errors"].append(err or "SEG read error")
        return refs

    refs["study_uid"] = get_required_tag(ds, "StudyInstanceUID", None)
    # Try direct FrameOfReferenceUID
    refs["frame_of_ref_uid"] = get_required_tag(ds, "FrameOfReferenceUID", None)

    # Common places to find referenced series:
    # - ReferencedSeriesSequence (0008,1115) at top level (if present)
    # - SharedFunctionalGroupsSequence / PerFrameFunctionalGroupsSequence / DerivationImageSequence / SourceImageSequence
    try:
        if "ReferencedSeriesSequence" in ds:
            for it in ds.ReferencedSeriesSequence:
                uid = getattr(it, "SeriesInstanceUID", None)
                if uid: refs["ref_series_uids"].add(uid)
    except Exception:
        pass

    except Exception:
        pass

    return refs

def extract_rtstruct_refs(rt_fp: str) -> Dict[str, Any]:
    """
    Step 5: Extract key references from an RTSTRUCT header to match against CT.
    We try to read:
      - StudyInstanceUID
      - FrameOfReferenceUID (via ReferencedFrameOfReferenceSequence)
      - Referenced CT SeriesInstanceUIDs (via RTReferencedSeriesSequence)
      - StructureSetROISequence and ROIName(s)
    """
    refs = {
        "study_uid": None,
        "frame_of_ref_uid": None,
        "ref_series_uids": set(),
        "roi_names": [],
        "valid_header": True,
        "errors": [],
    }
    ds, err = safe_read_header(rt_fp)
    if ds is None:
        refs["valid_header"] = False
        refs["errors"].append(err or "RTSTRUCT read error")
        return refs

    refs["study_uid"] = get_required_tag(ds, "StudyInstanceUID", None)

    # Frame of reference UID
    try:
        if "ReferencedFrameOfReferenceSequence" in ds:
            for rfor in ds.ReferencedFrameOfReferenceSequence:
                fuid = getattr(rfor, "FrameOfReferenceUID", None)
                if fuid: refs["frame_of_ref_uid"] = fuid
    except Exception:
        pass

    # CT series references
    try:
        if "RTReferencedStudySequence" in ds:
            for rstud in ds.RTReferencedStudySequence:
                if "RTReferencedSeriesSequence" in rstud:
                    for rser in rstud.RTReferencedSeriesSequence:
                        suid = getattr(rser, "SeriesInstanceUID", None)
                        if suid: refs["ref_series_uids"].add(suid)
    except Exception:
        pass

    # ROI names
    try:
        if "StructureSetROISequence" in ds:
            for roi in ds.StructureSetROISequence:
                name = getattr(roi, "ROIName", None)
                if name: refs["roi_names"].append(str(name))
    except Exception:
        pass

    return refs

# ---------------------------
# Main pipeline
# ---------------------------

def build_index(root_dir: str, out_csv: str = "index.csv"):
    """
    Execute 5-step validation and write a per-patient index.csv.
    A 'patient' here is identified by the folder name starting with 'LUNG1-*'.
    """
    # Step 1: find files by expected patterns
    patterns = discover_by_directory_heuristics(root_dir)
    ct_files = patterns["CT"]
    rt_files = patterns["RTSTRUCT"]
    seg_files = patterns["SEG"]

    # Group files by patient
    patients = defaultdict(lambda: {"CT": [], "RTSTRUCT": [], "SEG": []})
    for fp in tqdm(ct_files, desc="Grouping CT files"):
        patients[patient_id_from_path(fp)]["CT"].append(fp)
    for fp in tqdm(rt_files, desc="Grouping RTSTRUCT files"):
        patients[patient_id_from_path(fp)]["RTSTRUCT"].append(fp)
    for fp in tqdm(seg_files, desc="Grouping SEG files"):
        patients[patient_id_from_path(fp)]["SEG"].append(fp)

    rows = []
    for patient_id, groups in tqdm(sorted(patients.items()), desc="Processing Patients", ):
        # -------------------------
        # Step 2: Modality & SOPClass checks and counting
        # -------------------------
        mod_counts = Counter()
        bad_headers = []

        def check_group(files, expect_one: bool = None, label: str = ""):
            """Count and quick-validate headers for a group (CT/RTSTRUCT/SEG)."""
            for fp in files:
                ds, err = safe_read_header(fp)
                if ds is None:
                    bad_headers.append(f"[{label}] {os.path.basename(fp)}: {err}")
                    continue
                modality = getattr(ds, "Modality", "UNKNOWN")
                sop = getattr(ds, "SOPClassUID", "UNKNOWN")
                mod_counts[(modality, sop)] += 1

            # Optional: log presence expectation (CT: >1; RTSTRUCT/SEG: ~1)
            if expect_one is not None:
                if expect_one and len(files) != 1:
                    bad_headers.append(f"[{label}] Expected exactly 1 file, found {len(files)}")
                if not expect_one and len(files) < 1:
                    bad_headers.append(f"[{label}] Expected >=1 file, found 0")

        check_group(groups["CT"], expect_one=False, label="CT")
        check_group(groups["RTSTRUCT"], expect_one=True, label="RTSTRUCT")
        check_group(groups["SEG"], expect_one=True, label="SEG")

        # -------------------------
        # Step 3: CT series integrity
        # We must split CT by SeriesInstanceUID and analyze each series.
        # -------------------------
        # Bucket CT files by SeriesInstanceUID
        ct_series_map = defaultdict(list)
        ct_series_brief = []
        for fp in groups["CT"]:
            ds, err = safe_read_header(fp)
            if ds is None:
                bad_headers.append(f"[CT] {os.path.basename(fp)}: {err}")
                continue
            suid = getattr(ds, "SeriesInstanceUID", None)
            ct_series_map[suid].append(fp)

        ct_series_reports = []
        study_uids_seen = set()
        for suid, flist in ct_series_map.items():
            rep = analyze_ct_series(flist)
            ct_series_reports.append(rep)
            if rep["study_uid"]:
                study_uids_seen.add(rep["study_uid"])

            # Keep a compact brief row for CSV
            ct_series_brief.append({
                "series_uid": rep["series_uid"],
                "num_slices": rep["num_slices"],
                "rows": rep["rows"],
                "cols": rep["cols"],
                "pix_spacing_ok": rep["pixel_spacing_consistent"],
                "thickness_ok": rep["slice_thickness_consistent"],
                "iop_ok": rep["has_iop"],
                "z_monotonic": rep["z_monotonic"],
            })

        # -------------------------
        # Step 4: Match SEG ↔ CT
        # -------------------------
        seg_reports = []
        for fp in groups["SEG"]:
            sref = extract_seg_refs(fp)
            # Match by StudyInstanceUID and/or SeriesInstanceUID among CT series
            matched_series = []
            for rep in ct_series_reports:
                # StudyInstanceUID match (coarse)
                ok_study = (sref["study_uid"] is None) or (sref["study_uid"] == rep["study_uid"])
                # FrameOfReferenceUID match (if available)
                ok_for = (sref["frame_of_ref_uid"] is None) or (sref["frame_of_ref_uid"] == rep["frame_of_ref_uid"])
                # SeriesInstanceUID match (if SEG reported any)
                ok_series = (not sref["ref_series_uids"]) or (rep["series_uid"] in sref["ref_series_uids"])
                if ok_study and ok_for and ok_series:
                    matched_series.append(rep["series_uid"])
            seg_reports.append({
                "file": fp,
                "study_uid": sref["study_uid"],
                "frame_of_ref_uid": sref["frame_of_ref_uid"],
                "ref_series_uids": sorted(list(sref["ref_series_uids"])) if sref["ref_series_uids"] else [],
                "matched_ct_series": matched_series,
                "errors": sref["errors"],
            })

        # -------------------------
        # Step 5: Match RTSTRUCT ↔ CT
        # -------------------------
        rt_reports = []
        for fp in groups["RTSTRUCT"]:
            rref = extract_rtstruct_refs(fp)
            matched_series = []
            for rep in ct_series_reports:
                ok_study = (rref["study_uid"] is None) or (rref["study_uid"] == rep["study_uid"])
                ok_for = (rref["frame_of_ref_uid"] is None) or (rref["frame_of_ref_uid"] == rep["frame_of_ref_uid"])
                ok_series = (not rref["ref_series_uids"]) or (rep["series_uid"] in rref["ref_series_uids"])
                if ok_study and ok_for and ok_series:
                    matched_series.append(rep["series_uid"])
            rt_reports.append({
                "file": fp,
                "study_uid": rref["study_uid"],
                "frame_of_ref_uid": rref["frame_of_ref_uid"],
                "ref_series_uids": sorted(list(rref["ref_series_uids"])) if rref["ref_series_uids"] else [],
                "roi_names": rref["roi_names"],
                "matched_ct_series": matched_series,
                "errors": rref["errors"],
            })

        # Final per-patient row assembly
        row = {
            "patient_id": patient_id,
            # Step 1 presence summary
            "num_ct_files": len(groups["CT"]),
            "num_rtstruct_files": len(groups["RTSTRUCT"]),
            "num_seg_files": len(groups["SEG"]),
            # "has_ct": int(len(groups["CT"]) > 1),        # Expect >1 CT slices
            # "has_rtstruct": int(len(groups["RTSTRUCT"]) >= 1),
            # "has_seg": int(len(groups["SEG"]) >= 1),

            # Step 2 modality counts (flattened as JSON)
            "modality_counts": json.dumps({f"{k[0]}|{k[1]}": v for k, v in mod_counts.items()}, ensure_ascii=False),

            # Step 3 CT series integrity summary (JSON list of brief dicts)
            "ct_series_summary": json.dumps(ct_series_brief, ensure_ascii=False),
            # "num_ct_series": len(ct_series_brief),

            # Collect warnings from CT
            "ct_warnings": json.dumps([w for rep in ct_series_reports for w in rep["warnings"]], ensure_ascii=False),

            # Step 4 SEG ↔ CT matching
            "seg_reports": json.dumps(seg_reports, ensure_ascii=False),

            # Step 5 RTSTRUCT ↔ CT matching
            "rtstruct_reports": json.dumps(rt_reports, ensure_ascii=False),

            # Generic errors from headers
            "header_errors": json.dumps(bad_headers, ensure_ascii=False),
        }

        rows.append(row)

    # Write index.csv
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"[OK] Wrote {out_csv} with {len(df)} patients.")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Scan & Index NSCLC-Radiomics-like dataset to index.csv")
    parser.add_argument("--root", required=True, help="Root directory containing LUNG1-* folders")
    parser.add_argument("--out", default="summary.csv", help="Output CSV path (default: index.csv)")
    args = parser.parse_args()

    build_index(args.root, args.out)