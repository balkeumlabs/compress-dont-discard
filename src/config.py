"""Single source of truth for the study.

Every windowing constant, SQI parameter, budget grid and seed lives here so that no
number in the paper can drift away from the number used in the code.

Nothing in this module reads data or has side effects beyond directory creation.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "proc"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

DALIA_RAW = DATA_RAW / "dalia" / "PPG_FieldStudy"
DALIA_PROC = DATA_PROC / "dalia"
VITALDB_RAW = DATA_RAW / "vitaldb"
VITALDB_PROC = DATA_PROC / "vitaldb"

for _d in (DATA_PROC, RESULTS, FIGURES, DALIA_PROC, VITALDB_PROC):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------------------
# PPG-DaLiA acquisition constants (verified against S1: every channel spans 9212 s)
# --------------------------------------------------------------------------------------

FS_BVP = 64          # Hz, wrist PPG  -- the transmitted waveform
FS_ACC = 32          # Hz, wrist 3-axis accelerometer -- the artifact cause
FS_ECG = 700         # Hz, chest ECG -- reference channel the label derives from
FS_ACTIVITY = 4      # Hz, activity annotation

WINDOW_S = 8.0       # DaLiA's own label window
SHIFT_S = 2.0        # DaLiA's own label shift

BVP_WIN = int(WINDOW_S * FS_BVP)      # 512 samples
BVP_HOP = int(SHIFT_S * FS_BVP)       # 128 samples
ACC_WIN = int(WINDOW_S * FS_ACC)      # 256 samples
ACC_HOP = int(SHIFT_S * FS_ACC)       # 64 samples
ACT_WIN = int(WINDOW_S * FS_ACTIVITY)  # 32 samples
ACT_HOP = int(SHIFT_S * FS_ACTIVITY)   # 8 samples

DALIA_SUBJECTS = [f"S{i}" for i in range(1, 16)]

# DaLiA activity codes (readme): 0 = transient/no activity annotation.
ACTIVITY_NAMES = {
    0: "transient",
    1: "sitting",
    2: "stairs",
    3: "table_soccer",
    4: "cycling",
    5: "driving",
    6: "lunch",
    7: "walking",
    8: "working",
}
# Activities involving substantial upper-body/wrist motion. Used only for reporting the
# mechanism, never as a model feature or as the label.
AMBULATORY_ACTIVITIES = {2, 3, 4, 7}

# --------------------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------------------

# Primary DaLiA label: elevated heart rate. 100 bpm is the textbook tachycardia
# threshold; the sensitivity grid is reported in the paper so the finding cannot be
# an artifact of one cut point.
HR_THRESHOLD_BPM = 100.0
HR_THRESHOLD_GRID = (90.0, 100.0, 110.0)

# VitalDB label: intraoperative hypotension, MAP < 65 mmHg sustained >= 1 min.
MAP_THRESHOLD_MMHG = 65.0
MAP_MIN_DURATION_S = 60.0

# --------------------------------------------------------------------------------------
# Signal quality indices (classical, no ML)
# --------------------------------------------------------------------------------------

# Cardiac band for the spectral relative-power SQI. Covers 30-240 bpm fundamentals.
SQI_BAND_HZ = (0.5, 4.0)
SQI_TOTAL_BAND_HZ = (0.0, 10.0)

# Plausible pulse rate range, converted to autocorrelation lags for the periodicity SQI.
HR_RANGE_BPM = (40.0, 180.0)

SQI_NAMES = ("skew", "relpow", "acorr")
SQI_COMPOSITE = "sqi"  # rank-averaged composite: the "device SQI" the admission gate uses

# Admission thresholds are expressed as the fraction of windows the device discards, so
# that selective and lossy policies can be compared at equal uplink cost. tau = 0 means
# admit everything.
CENSOR_RATES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)

# --------------------------------------------------------------------------------------
# Codec grid -- the "drop bits" axis
# --------------------------------------------------------------------------------------

DECIMATION_FACTORS = (1, 2, 4, 8)          # 64, 32, 16, 8 Hz
BIT_DEPTHS = (16, 12, 10, 8, 6, 4, 3, 2)   # uniform quantiser, per-window range
ZLIB_LEVEL = 6

# --------------------------------------------------------------------------------------
# Federated protocol
# --------------------------------------------------------------------------------------

N_ROUNDS = 30
LOCAL_EPOCHS = 1
CLIENT_FRACTION = 1.0     # 15 DaLiA subjects: full participation, so partial
                          # participation cannot be confused with our censoring effect
ROUNDS_GRID = (1, 5, 10, 20, 30, 50)
N_CLIENTS_GRID = (5, 10, 15, 30, 60, 120)  # via session sharding / VitalDB cases

# Horvitz-Thompson inverse-inclusion weights are clipped to keep variance finite.
HT_WEIGHT_CLIP = 10.0
HT_MIN_STRATUM_COUNT = 5

# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------

SEEDS = tuple(range(10))          # 10 seeds everywhere; report mean +/- 95% CI
CI_Z = 1.96
TEST_FRACTION = 0.3               # held-out, uncensored, stratified: evaluation is always
                                  # against the true population, never the censored one

RAPL_PATH = "/sys/class/powercap/intel-rapl:0/energy_uj"
