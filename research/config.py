from pathlib import Path

ZIP_PATH = Path("/mnt/c/Users/manis/Downloads/SmartphoneSensorData_PublicBus.zip")
WORK_DIR = Path("/home/JAAT-HACKER/mendeley_work/research_splits")
OUTPUT_DIR = Path("/mnt/c/Users/manis/OneDrive/Desktop/avyakta/research/outputs")
REPO_ROOT = Path("/mnt/c/Users/manis/OneDrive/Desktop/avyakta")

GRAVITY = 9.80665
TARGET_HZ = 20.0
SEEDS = [42, 101, 202, 303, 404]

# Strict trip-level holdout assignments (no trip appears in >1 split)
VAL_TRIPS = {
    "2015-05-26 06_21_38",
    "DATA_2015_05_16_12_04_58_645_down",
    "DATA_2015_05_19_11_45_52_015_down",
    "DATA_2015_05_27_17_12_40_342_up",
    "DATA_2015_06_03_17_02_00_655_up",
}

TEST_TRIPS = {
    "2015-05-26 05_45_31",
    "2015-05-26 07_00_45",
    "2015-05-26 08_05_30",
    "DATA_2015_05_16_10_43_20_923_up",
    "DATA_2015_05_16_10_44_01_231_up",
    "DATA_2015_05_16_12_05_26_97_down",
    "DATA_2015_05_19_10_23_03_013_up",
    "DATA_2015_06_03_18_26_05_387_down",
}

HIGHRATE_TEST_TRIPS = {
    "DATA_2015_05_27_17_56_44_375_unmerged",
    "DATA_2015_05_27_18_27_06_149_down",
    "DATA_2015_06_03_17_02_03_306_up",
    "DATA_2015_06_03_18_26_08_554_down",
    "DATA_2015_05_27_17_12_44_590_up",
}

# Only genuine road-surface defects count as positive anomaly targets
ANOMALY_TAG_PREFIXES = ("pothhole", "pothole", "bumper", "brokenroad")
# Context driving maneuvers tracked separately (turns, bus stops, traffic)
CONTEXT_TAG_PREFIXES = ("busstop", "turn", "busyroad", "junction", "island", "overtake", "dummy")
