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
