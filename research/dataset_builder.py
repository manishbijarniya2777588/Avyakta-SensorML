"""
Phase 2: Reproducible Dataset Manifest, MD5 Deduplication, Unit/Rate Validation,
Multi-Modal Sensor Alignment, and Trip-Level Split Builder.
"""
import collections
import csv
import datetime as dt
import hashlib
import json
import os
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import (
    ANOMALY_TAG_PREFIXES,
    GRAVITY,
    HIGHRATE_TEST_TRIPS,
    OUTPUT_DIR,
    TARGET_HZ,
    TEST_TRIPS,
    VAL_TRIPS,
    WORK_DIR,
    ZIP_PATH,
)


def parse_timestamp_seconds(token: str) -> Optional[float]:
    t = token.strip()
    if not t:
        return None
    # Numeric ms (e.g. 60806407)
    try:
        return float(t) / 1000.0
    except ValueError:
        pass
    # Date-time string "MM/DD/YYYY HH:MM:SS"
    for fmt in ("%m/%d/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%H:%M:%S"):
        try:
            d = dt.datetime.strptime(t, fmt)
            if fmt == "%H:%M:%S":
                d = d.replace(year=2015, month=5, day=26)
            return d.timestamp()
        except ValueError:
            continue
    return None


def reconstruct_timestamps_and_hz(raw_tokens: List[str]) -> Tuple[np.ndarray, float]:
    """Reconstruct smooth monotonic timestamps in seconds & estimate actual sampling Hz."""
    n = len(raw_tokens)
    if n < 2:
        return np.zeros(n, dtype=np.float64), 0.0

    # Check numeric ms vs 1-sec string buckets
    first_num = None
    try:
        first_num = float(raw_tokens[0])
    except ValueError:
        first_num = None

    if first_num is not None:
        arr = np.empty(n, dtype=np.float64)
        valid = 0
        for i, tok in enumerate(raw_tokens):
            try:
                arr[i] = float(tok) / 1000.0
                valid += 1
            except ValueError:
                arr[i] = arr[i - 1] if i > 0 else 0.0
        diffs = np.diff(arr)
        pos = diffs[diffs > 1e-4]
        if len(pos) > 5:
            med_dt = float(np.median(pos))
            hz = 1.0 / med_dt if med_dt > 0 else 0.0
            arr = arr - arr[0]
            # Fix any non-monotonic jitter
            for i in range(1, n):
                if arr[i] <= arr[i - 1]:
                    arr[i] = arr[i - 1] + med_dt
            return arr, hz

    # String-second timestamps: group identical seconds and interpolate sub-second steps
    parsed = [parse_timestamp_seconds(tok) for tok in raw_tokens]
    base = next((p for p in parsed if p is not None), 0.0)
    sec_vals = np.array([p - base if p is not None else -1.0 for p in parsed], dtype=np.float64)

    # Fill missing timestamps linearly
    counts_per_sec = collections.Counter(int(round(v)) for v in sec_vals if v >= 0)
    inner_counts = [c for c in counts_per_sec.values() if c > 0]
    hz = float(np.median(inner_counts[1:-1])) if len(inner_counts) > 3 else (float(np.median(inner_counts)) if inner_counts else 20.0)
    hz = max(1.0, hz)

    # Distribute samples evenly within each integer second bucket
    out = np.empty(n, dtype=np.float64)
    i = 0
    last_t = 0.0
    while i < n:
        cur_s = sec_vals[i]
        if cur_s < 0:
            last_t += 1.0 / hz
            out[i] = last_t
            i += 1
            continue
        j = i
        while j < n and sec_vals[j] == cur_s:
            j += 1
        bucket_len = j - i
        step = 1.0 / max(bucket_len, int(round(hz))) if bucket_len > 1 else 1.0 / hz
        start_t = max(cur_s, last_t + 1.0 / hz) if i > 0 else cur_s
        for k in range(bucket_len):
            out[i + k] = start_t + k * step
        last_t = out[j - 1]
        i = j

    return out - out[0], hz


def parse_motion_stream(raw_bytes: bytes) -> Tuple[np.ndarray, np.ndarray, List[str], float]:
    """Parse ACC, LACC, or GYR CSV/TXT into (t_sec, xyz_array, labels, estimated_hz)."""
    lines = raw_bytes.decode("utf-8", "ignore").splitlines()
    xyz = []
    ts_tokens = []
    labels = []
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith("//"):
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) < 3:
            continue
        try:
            x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
        except ValueError:
            continue
        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
            continue
        xyz.append((x, y, z))
        ts_tokens.append(parts[3] if len(parts) >= 4 else "")
        labels.append(parts[4].rstrip("+").strip() if len(parts) >= 5 else "")

    if not xyz:
        return np.zeros(0), np.zeros((0, 3)), [], 0.0

    t_sec, hz = reconstruct_timestamps_and_hz(ts_tokens)
    return t_sec, np.asarray(xyz, dtype=np.float64), labels, hz


def parse_gps_stream(raw_bytes: bytes) -> Tuple[np.ndarray, np.ndarray]:
    """Parse GPS into (t_sec, [lat, lon, speed_ms, alt])."""
    lines = raw_bytes.decode("utf-8", "ignore").splitlines()
    rows = []
    ts_tokens = []
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith("//"):
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) < 3:
            continue
        try:
            lat, lon = float(parts[0]), float(parts[1])
            spd = float(parts[2]) if len(parts) >= 3 and parts[2] else 0.0
            alt = float(parts[3]) if len(parts) >= 4 and parts[3] else 0.0
            t_idx = 4 if len(parts) >= 5 else 2
        except ValueError:
            continue
        rows.append((lat, lon, max(0.0, spd), alt))
        ts_tokens.append(parts[t_idx] if t_idx < len(parts) else "")
    if not rows:
        return np.zeros(0), np.zeros((0, 4))
    t_sec, _ = reconstruct_timestamps_and_hz(ts_tokens)
    return t_sec, np.asarray(rows, dtype=np.float64)


def label_to_binary_and_type(lbl: str) -> Tuple[int, str]:
    """Map raw Mendeley tag string to (is_road_defect, clean_type)."""
    low = lbl.strip().lower()
    if not low:
        return 0, "Normal"
    for pref in ("pothhole", "pothole"):
        if pref in low:
            return 1, "Pothole"
    if "bumper" in low:
        return 1, "Bumper"
    if "brokenroad" in low:
        return 1, "BrokenRoad"
    if "turn" in low:
        return 0, "Turn"
    if "busstop" in low:
        return 0, "BusStop"
    if "busyroad" in low or "junction" in low or "island" in low or "overtake" in low:
        return 0, "TrafficContext"
    return 0, "Normal"


def resample_stream(
    t_sec: np.ndarray,
    acc_g: np.ndarray,
    gyr_data: Optional[Tuple[np.ndarray, np.ndarray]],
    gps_vals: Optional[np.ndarray],
    labels: Optional[List[str]],
    target_hz: float = TARGET_HZ,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Resample Accel (g), Gyr (rad/s), GPS speed (m/s), and nearest-neighbor labels to uniform target_hz."""
    dur = float(t_sec[-1] - t_sec[0]) if len(t_sec) > 1 else 0.0
    if dur <= 0.1 or len(t_sec) < 10:
        n = len(t_sec)
        g_out = gyr_data[1] if gyr_data is not None and len(gyr_data[1]) == n else np.zeros((n, 3))
        spd_out = gps_vals[:, 2] if gps_vals is not None and len(gps_vals) == n else np.zeros(n)
        lbls = labels if labels is not None else ["Normal"] * n
        bin_lbl = np.array([label_to_binary_and_type(x)[0] for x in lbls], dtype=np.int32)
        clean_lbl = [label_to_binary_and_type(x)[1] for x in lbls]
        return t_sec, acc_g, g_out, spd_out, bin_lbl, clean_lbl

    dt_step = 1.0 / target_hz
    t_grid = np.arange(t_sec[0], t_sec[-1], dt_step, dtype=np.float64)
    if len(t_grid) < 20:
        t_grid = np.linspace(t_sec[0], t_sec[-1], max(20, len(t_sec)), dtype=np.float64)

    acc_res = np.column_stack([np.interp(t_grid, t_sec, acc_g[:, d]) for d in range(3)])

    if gyr_data is not None and len(gyr_data[0]) > 5:
        g_t, g_xyz = gyr_data
        # Align gyroscope span to accelerometer trip span when wall-clock lengths differ slightly
        g_t_scaled = np.linspace(t_sec[0], t_sec[-1], len(g_xyz), dtype=np.float64) if len(g_xyz) != len(t_sec) else t_sec
        gyr_res = np.column_stack([np.interp(t_grid, g_t_scaled, g_xyz[:, d]) for d in range(3)])
    else:
        gyr_res = np.zeros((len(t_grid), 3), dtype=np.float64)

    if gps_vals is not None and len(gps_vals) > 0:
        # gps_vals columns: lat, lon, speed, alt; assume GPS spans roughly same trip duration if timestamps were wall-clock shifted
        gps_t = np.linspace(t_sec[0], t_sec[-1], len(gps_vals), dtype=np.float64)
        spd_res = np.interp(t_grid, gps_t, gps_vals[:, 2])
    else:
        spd_res = np.zeros(len(t_grid), dtype=np.float64)

    if labels is not None and len(labels) == len(t_sec):
        idx_nn = np.searchsorted(t_sec, t_grid, side="left")
        idx_nn = np.clip(idx_nn, 0, len(t_sec) - 1)
        clean_lbl = [label_to_binary_and_type(labels[k])[1] for k in idx_nn]
        bin_lbl = np.array([label_to_binary_and_type(labels[k])[0] for k in idx_nn], dtype=np.int32)
    else:
        clean_lbl = ["Unlabeled"] * len(t_grid)
        bin_lbl = np.zeros(len(t_grid), dtype=np.int32)

    return t_grid, acc_res, gyr_res, spd_res, bin_lbl, clean_lbl


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = []
    seen_md5: Dict[str, str] = {}
    trips_files: Dict[str, Dict[str, zipfile.ZipInfo]] = collections.defaultdict(dict)
    trip_meta: Dict[str, Dict[str, str]] = collections.defaultdict(dict)

    print("Scanning full 486 MB archive:", ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as zf:
        infos = sorted([i for i in zf.infolist() if not i.is_dir()], key=lambda x: x.filename)

        # Pass 1: parse metadata files (DeviceInfo, Vehicle) and index sensor files per trip
        for info in infos:
            parts = info.filename.split("/")
            city = parts[1] if len(parts) > 2 else "Root"
            trip_id = "/".join(parts[1:-1]) if len(parts) > 2 else parts[0]
            base = os.path.basename(info.filename)
            up = base.upper()

            if base.startswith("DeviceInfo") and info.file_size < 10000:
                txt = zf.read(info).decode("utf-8", "ignore").strip().replace("\n", " | ")
                trip_meta[trip_id]["device"] = txt[:100]
            elif base.startswith("Vehicle") and info.file_size < 10000:
                txt = zf.read(info).decode("utf-8", "ignore").strip().replace("\n", " | ")
                trip_meta[trip_id]["vehicle"] = txt[:100]

            if info.filename.lower().endswith(".txt"):
                if up.startswith("ACC"):
                    trips_files[trip_id]["ACC"] = info
                elif up.startswith("LACC"):
                    trips_files[trip_id]["LACC"] = info
                elif up.startswith("GYR"):
                    trips_files[trip_id]["GYR"] = info
                elif up.startswith("GPS"):
                    trips_files[trip_id]["GPS"] = info

        # Pass 2: process every file, compute MD5, build full manifest, and export leakage-free splits
        train_acc_blocks, train_lacc_blocks = [], []
        split_trips_saved = collections.Counter()
        exclusion_counts = collections.Counter()

        for info in infos:
            parts = info.filename.split("/")
            city = parts[1] if len(parts) > 2 else "Root"
            trip_folder = parts[2] if len(parts) > 3 else (parts[1] if len(parts) > 2 else "Root")
            trip_id = "/".join(parts[1:-1]) if len(parts) > 2 else parts[0]
            base = os.path.basename(info.filename)
            up = base.upper()

            sensor_type = (
                "ACC" if up.startswith("ACC")
                else "LACC" if up.startswith("LACC")
                else "GYR" if up.startswith("GYR")
                else "GPS" if "GPS" in up
                else "AUX"
            )

            entry = {
                "filename": info.filename,
                "city": city,
                "trip_folder": trip_folder,
                "trip_id": trip_id,
                "sensor_type": sensor_type,
                "file_size": info.file_size,
                "md5": "",
                "sample_count": 0,
                "estimated_hz": 0.0,
                "duration_sec": 0.0,
                "median_mag_g": 0.0,
                "defect_tags": 0,
                "split": "none",
                "status": "excluded",
                "exclusion_reason": "non_motion_auxiliary_file",
                "device": trip_meta.get(trip_id, {}).get("device", "Unknown"),
                "vehicle": trip_meta.get(trip_id, {}).get("vehicle", "Public Bus"),
            }

            if sensor_type not in ("ACC", "LACC"):
                exclusion_counts[entry["exclusion_reason"]] += 1
                manifest.append(entry)
                continue

            if not info.filename.lower().endswith(".txt") or info.file_size < 1000:
                entry["exclusion_reason"] = "too_small_or_non_txt"
                exclusion_counts[entry["exclusion_reason"]] += 1
                manifest.append(entry)
                continue

            raw_bytes = zf.read(info)
            md5 = hashlib.md5(raw_bytes).hexdigest()
            entry["md5"] = md5
            if md5 in seen_md5:
                entry["exclusion_reason"] = f"duplicate_md5_of:{seen_md5[md5]}"
                exclusion_counts["duplicate_md5"] += 1
                manifest.append(entry)
                continue
            seen_md5[md5] = info.filename

            t_sec, xyz_raw, labels, est_hz = parse_motion_stream(raw_bytes)
            entry["sample_count"] = int(len(xyz_raw))
            entry["estimated_hz"] = round(est_hz, 2)
            entry["duration_sec"] = round(float(t_sec[-1] - t_sec[0]) if len(t_sec) > 1 else 0.0, 2)

            if len(xyz_raw) < 40:
                entry["exclusion_reason"] = "insufficient_samples(<40)"
                exclusion_counts[entry["exclusion_reason"]] += 1
                manifest.append(entry)
                continue

            xyz_g = xyz_raw / GRAVITY
            mags = np.linalg.norm(xyz_g, axis=1)
            med_g = float(np.median(mags))
            entry["median_mag_g"] = round(med_g, 4)

            if sensor_type == "ACC" and not (0.75 <= med_g <= 1.30):
                entry["exclusion_reason"] = f"uncalibrated_acc_scale(median_g={med_g:.2f})"
                exclusion_counts["uncalibrated_acc_scale"] += 1
                manifest.append(entry)
                continue
            if sensor_type == "LACC" and med_g > 0.35:
                entry["exclusion_reason"] = f"uncalibrated_lacc_scale(median_g={med_g:.2f})"
                exclusion_counts["uncalibrated_lacc_scale"] += 1
                manifest.append(entry)
                continue

            defect_count = sum(1 for l in labels if label_to_binary_and_type(l)[0] == 1)
            entry["defect_tags"] = defect_count

            # Assign strict trip-level split
            if trip_folder in VAL_TRIPS:
                split = "val_labeled"
            elif trip_folder in TEST_TRIPS:
                split = "test_labeled"
            elif trip_folder in HIGHRATE_TEST_TRIPS:
                split = "test_highrate"
            elif city == "Durgapur" and ("DATA_" in trip_folder or "2015-" in trip_folder):
                # Do NOT leak duplicate/other labeled Durgapur trips into unlabeled train
                entry["exclusion_reason"] = "reserved_durgapur_labeled_or_sister_trip"
                exclusion_counts["reserved_durgapur_labeled_or_sister_trip"] += 1
                manifest.append(entry)
                continue
            else:
                split = f"train_unlabeled_{sensor_type.lower()}"

            entry["split"] = split
            entry["status"] = "included"
            entry["exclusion_reason"] = "none"

            # Load companion GYR and GPS for labeled trips (when available in same folder)
            gyr_data = None
            gps_arr = None
            if split in ("val_labeled", "test_labeled", "test_highrate") and sensor_type == "ACC":
                if "GYR" in trips_files[trip_id]:
                    g_t, g_raw, _, _ = parse_motion_stream(zf.read(trips_files[trip_id]["GYR"]))
                    if len(g_raw) > 5:
                        gyr_data = (g_t, g_raw)
                if "GPS" in trips_files[trip_id]:
                    _, gps_arr = parse_gps_stream(zf.read(trips_files[trip_id]["GPS"]))

                t_r, acc_r, gyr_r, spd_r, bin_r, clean_r = resample_stream(
                    t_sec, xyz_g, gyr_data, gps_arr, labels, TARGET_HZ
                )
                trip_slug = trip_folder.replace(" ", "_")
                out_dir = WORK_DIR / split
                out_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    out_dir / f"{trip_slug}.npz",
                    t_sec=t_r,
                    acc_g=acc_r,
                    gyr_rads=gyr_r,
                    speed_ms=spd_r,
                    y_bin=bin_r,
                    y_tag=np.array(clean_r),
                    orig_hz=np.array([est_hz]),
                    city=np.array([city]),
                )
                split_trips_saved[split] += 1
            elif split.startswith("train_unlabeled"):
                # Resample unlabeled streams to TARGET_HZ (20 Hz) for consistent physical windowing
                t_r, acc_r, _, _, _, _ = resample_stream(t_sec, xyz_g, None, None, None, TARGET_HZ)
                # Filter gross hardware saturation spikes
                mag_r = np.linalg.norm(acc_r, axis=1)
                if np.percentile(mag_r, 99.5) > 12.0:
                    entry["status"] = "excluded"
                    entry["split"] = "none"
                    entry["exclusion_reason"] = "extreme_hardware_saturation(>12g)"
                    exclusion_counts["extreme_hardware_saturation"] += 1
                    manifest.append(entry)
                    continue
                if sensor_type == "ACC":
                    train_acc_blocks.append((trip_folder, city, acc_r))
                else:
                    train_lacc_blocks.append((trip_folder, city, acc_r))
                split_trips_saved[split] += 1

            manifest.append(entry)

    # Save resampled train arrays efficiently (chunked by stream)
    for kind, blocks in [("train_acc", train_acc_blocks), ("train_lacc", train_lacc_blocks)]:
        out_dir = WORK_DIR / kind
        out_dir.mkdir(parents=True, exist_ok=True)
        for idx, (tfolder, city, arr) in enumerate(blocks):
            np.save(out_dir / f"{idx:03d}_{city}_{tfolder.replace(' ', '_')[:30]}.npy", arr.astype(np.float32))

    # Write dataset_manifest.csv and dataset_manifest.json
    manifest_csv = OUTPUT_DIR / "dataset_manifest.csv"
    with open(manifest_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)

    summary = {
        "zip_path": str(ZIP_PATH),
        "target_resample_hz": TARGET_HZ,
        "total_archive_files": len(manifest),
        "included_files": sum(1 for m in manifest if m["status"] == "included"),
        "excluded_files": sum(1 for m in manifest if m["status"] == "excluded"),
        "exclusion_reasons": dict(exclusion_counts),
        "splits_file_counts": dict(split_trips_saved),
        "train_acc_samples_20hz": int(sum(len(b[2]) for b in train_acc_blocks)),
        "train_lacc_samples_20hz": int(sum(len(b[2]) for b in train_lacc_blocks)),
        "manifest": manifest,
    }
    with open(OUTPUT_DIR / "dataset_manifest.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("Manifest saved:", manifest_csv)
    print(f"Total files: {summary['total_archive_files']}, Included: {summary['included_files']}, Excluded: {summary['excluded_files']}")
    print("Exclusion breakdown:", dict(exclusion_counts))
    print("Splits saved:", dict(split_trips_saved))
    print(f"Train 20Hz samples -> ACC: {summary['train_acc_samples_20hz']:,}, LACC: {summary['train_lacc_samples_20hz']:,}")


if __name__ == "__main__":
    main()
