"""
IRAT major project | shared settings for every tier.

Every path, constant and data source lives here, so no script has its own
hidden copy. Change a value here only after updating docs/architecture.md.
"""
from pathlib import Path

# ---------------- folders ----------------
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REFERENCE = ROOT / "data" / "reference"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
BASELINE = ROOT / "baseline_minor" / "results"
MINOR_MODELS = ROOT / "baseline_minor" / "models"   # best.pt and resnet50_severity.pth

# ---------------- input files ----------------
WARD_MAP = RAW / "bbmp_wards_198.geojson"
FIX_MY_STREET = RAW / "fix_my_street_clean_v2.csv"      # no personal data
WORK_ORDERS = RAW / "work_orders_by_category.csv"
GRIEVANCES = RAW / "citizen-grievances.csv.gz"
WARD_NAMES = REFERENCE / "ward_name_map.csv"
WARD_TABLE = PROCESSED / "ward_table.csv"

# Pinned to one version, so results do not change when the source is updated
GRIEVANCES_URL = ("https://raw.githubusercontent.com/Vonter/bbmp-citizen-grievances/"
                  "d5f684c452af479ffdf577f6574873857041e0cc/data/citizen-grievances.csv.gz")
GRIEVANCES_SHA256 = "cd7c20690a52e7a64243c61dbe8125cbb384aa886be59ebe2d7c9c21a148c37d"

# ---------------- constants (see docs/architecture.md) ----------------
H3_RESOLUTION = 9                       # about 0.105 square km per cell
YOLO_CONF = 0.30                        # detection threshold used in the minor paper
SENSOR_WEIGHT = {"camera": 1.0, "imu": 0.6}
DECAY_LAMBDA = 0.1                      # per day
AHP_PAIRWISE = [[1, 2, 4], [1 / 2, 1, 2], [1 / 4, 1 / 2, 1]]   # severity, traffic, confidence
AHP_WEIGHTS = (0.571, 0.286, 0.143)
AHP_RANDOM_INDEX = {3: 0.58}
SEVERITY_SCORE = {"Low": 0.33, "Medium": 0.67, "High": 1.00, "Unknown": 0.33}
PRIORITY_HIGH, PRIORITY_MEDIUM = 0.70, 0.40

# ---------------- pothole severity grades (Phase 3, script 09) ----------------
# Depth grade: FHWA Distress Identification Manual (Miller & Bellinger 2014):
#   Low <= 25 mm, Medium > 25 to 50 mm, High > 50 mm. IRC:82-2015 Sec. 7.5.3.4 and
#   the ASTM D6433 depth rows use the same breaks.
SEVERITY_DEPTH_MM = (25, 50)
SEVERITY_DEPTH_MM_ARXIV = (20, 50)      # arXiv 2611.16061 Table XIV, comparison only
# ASTM D6433 pothole matrix (depth x average diameter). Below the smallest depth or
#   diameter a hole gets no ASTM grade; above the largest diameter the grade comes
#   from depth alone (<= 25 mm Medium, otherwise High).
ASTM_MIN_DEPTH_MM = 13
SEVERITY_SIZE_MM = (200, 450)           # ASTM diameter bands; width stands in for diameter
ASTM_MIN_WIDTH_MM = 100
ASTM_MAX_WIDTH_MM = 750

# ---------------- camera + IMU fusion (Phase 3, scripts 10 onward) ----------------
# Design agreed 15 Dec 2026 (docs: currenttask section 2a). RoadSens-4M only.
FUSION_WINDOW_S = 2.0                   # scored unit: non-overlapping windows, length fixed, not tuned
FUSION_SESSIONS = (88, 89, 91, 92, 93, 94, 95, 96, 98, 99, 100, 101, 102, 103)   # have video (90, 97 deleted)
ROUTE_NEAR_M = 25.0                     # [Assumed] a GPS point is "on" another drive's path within this
ROUTE_SHARE_MIN = 0.30                  # [Assumed] two sessions share a route if this share of the
                                        # shorter one's 1 s points lie on the other's path

FUSION_NO_VIDEO = (99,)                 # in FUSION_SESSIONS but its video was removed from Google Drive
                                        # ("file does not exist", checked 15 Dec 2026): scripts 12 and 13 leave it out
FUSION_DETREND_S = 1.0                  # IMU: vertical acceleration minus its 1 s rolling mean (centred)
FUSION_LAG_GRID_S = (-1.0, 2.0, 0.25)   # camera event = track's last frame + lag; lag searched on tuning sessions
                                        # only (start, stop inclusive, step), same lag for every camera arm

# ---------------- Bengaluru complaint rules (Tier 5) ----------------
UTM_BENGALURU = 32643                   # metres, for areas and distances
COMPLAINT_YEARS = (2020, 2024)          # years that use the 198-ward names
# Channels a member of the public uses. Newspapers, control rooms, officials and
# two channels whose meaning is unknown (BBMP-UDP, BBMP AI) are left out of the
# main count; the table also keeps an all-channel count for a sensitivity check.
CITIZEN_CHANNELS = {
    "Nammabengaluru App", "Whatsapp", "Sahaaya Helpline", "Sahaaya App", "Social Network",
    "BBMP Website", "Email", "CC EMail", "e-Janaspandhana", "Smart City Portal",
    "Smart City Mobile App", "Chatbot", "Swachhata-MoUD",
}
