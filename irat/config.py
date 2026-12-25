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

# ---------------- Phase 4: simulator and map (design approved 16 Dec 2026, currenttask 2a) ----------------
# BMTC GTFS (github.com/Vonter/bmtc-gtfs, ODbL 1.0). The saved zip is checked against this SHA256, so a feed
# that was updated later fails loudly instead of changing results. feed_version 20261204, fetched 16 Dec 2026.
BMTC_GTFS_URL = "https://raw.githubusercontent.com/Vonter/bmtc-gtfs/main/gtfs/bmtc.zip"
BMTC_GTFS_SHA256 = "8f4c4db3a7927b46fef7e4ccb670142dd8cc12a3502537e1cf3f2cdd9526741b"
BMTC_GTFS_ZIP = RAW / "bmtc_gtfs.zip"
SIM_RESOLUTIONS = (8, 9, 10)            # H3 sweep (architecture.md, Tier 2)
SIM_STEP_M = 25.0                       # [Assumed] roads and bus shapes are cut into pieces this long; each piece
                                        # counts at its midpoint (cells at res 10 are about 114 m wide)

# ---------------- Phase 4: simulated potholes (script 19) ----------------
SIM_START_DATE = "2027-04-01"           # [Assumed, new] day 0 of every run: before the monsoon, like the FMS 2022 window
SIM_DAYS = 365                          # one simulated year, daily steps
SIM_SEEDS_TUNE = tuple(range(1, 6))     # 5 seeds: thresholds and N are chosen here
SIM_SEEDS_TEST = tuple(range(101, 121)) # 20 seeds: scored once; never overlap the tuning seeds
SIM_REPAIR_MEDIAN_DAYS = 45             # [Assumed] median days from appearance to repair; sweep below
SIM_REPAIR_MEDIAN_SWEEP = (7, 45, 90)   # FMS 2022 survival estimate: 45% done by 39 days; official claims 2 to 7 days
SIM_ARRIVAL_SCALE = 1.0                 # [Assumed] x standing potholes of FMS 2022 (8,523); sweep below
SIM_ARRIVAL_SWEEP = (0.5, 1.0, 2.0)
SIM_MONSOON_MULT = 3.0                  # [Assumed] arrivals per day in the monsoon months; sweep below
SIM_MONSOON_SWEEP = (1.0, 3.0, 15.0)
SIM_MONSOON_MONTHS = (6, 7, 8, 9, 10, 11)   # [Assumed] June to November

# ---------------- Phase 4: virtual bus passes (script 20) ----------------
SIM_DETECT_PER_PASS = 33 / 68           # [Measured] per-pass detection of a sure pothole (script 12 tracking); upper value below
SIM_DETECT_UPPER = 39 / 68              # [Measured] upper end of the same count
SIM_EQUIPPED_SHARE = 0.05               # [Assumed] share of bus trips with a camera; sweep below
SIM_EQUIPPED_SWEEP = (0.01, 0.05, 0.10)
SIM_ROUTE_BUFFER_M = 15.0               # [Assumed] a bus sees a pothole that lies within this distance of its route shape
SIM_GPS_SD_M = 5.0                      # [Assumed] sd of GPS error per axis; GPS.gov: phones typically within 4.9 m radius under open
                                        # sky, worse near buildings; sweep below (0 = no error)
SIM_GPS_SWEEP = (0.0, 5.0, 15.0)
SIM_FA_PER_KM = 0.52                    # PROVISIONAL false alarms per km of bus route until the eye check (06f) is read; 0.52 = the 3
                                        # unchecked good-road tracks on 5.738 km, if all are false [Measured upper end]
SIM_FA_SWEEP = (0.052, 0.52, 14.3)      # 1/10 of the above; the above; X1-X6 rate (40 false tracks on 2.788 km) [Measured]
SIM_REPEAT_FA_SHARE = 0.0               # [Assumed] share of route cells with a fixed look-alike that fools the detector again and again
SIM_REPEAT_FA_P = 0.3                   # [Assumed] chance that such a look-alike is detected on a pass; sensitivity run: share 0.02

# ---------------- Phase 4: the map and the baselines (script 21) ----------------
MAP_PRIOR = 0.2                         # [Assumed] starting chance that a route cell has a pothole; sweep below
MAP_PRIOR_SWEEP = (0.05, 0.2, 0.5)
MAP_Q_FLOOR = 0.001                     # [Assumed] the map never believes a false alarm chance below this
MAP_ODDS_CLIP = 100.0                   # [Assumed] odds are kept between 1/100 and 100 so a cell can always recover
MAP_THRESHOLD_GRID = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)   # flag a cell when its posterior is at least this
BASELINE_DECAY_PER_DAY = 0.1            # [Measured: minor project notebook cell 20] weight exp(-0.1 x days)
BASELINE_HDBSCAN = (3, 3)               # [Measured: minor project notebook] min_cluster_size, min_samples (haversine, eom)
B1_THRESHOLD_GRID = (0.5, 1.0, 2.0, 4.0, 8.0)   # B1 flags a cell when its decayed detection count S is at least this (tuned on tuning
                                        # seeds). Up to 1 this is the minor project's confidence min(S, 1); above 1 it is the same method tuned harder
B2_THRESHOLD_GRID = (1.0, 2.0, 4.0, 8.0)        # same for B2
B2_CLEAR_GRID = (2, 5, 10, 20)          # B2 clears a cell after this many passes without a detection (tuned on tuning seeds)
BASELINE_ZONES = "euclidean on UTM metres"   # [Assumed equivalent] the minor project used haversine; about 5x faster, 97.6 to 99.5% same labels
MATCH_FA_THRESHOLD = 0.5                # the false alarm cell-days of the map at this posterior threshold are the target all methods are tuned to

# ---------------- Phase 4: test seeds, sweeps and break-even (script 22) ----------------
SIM_FA_MEASURED_LOW = 0.35              # [Measured] 2 of the 3 good-road tracks on 5.738 km (track 88-5 is unsure)
SIM_FA_BREAKEVEN_GRID = (0.052, SIM_FA_MEASURED_LOW, 0.52, 1.0, 2.0, 4.0, 8.0, 14.3)   # true false alarms per km tried for the break-even
SIM_REPEAT_SENS_SHARE = 0.02            # [Assumed] share of route cells with a fixed look-alike in the sensitivity run
EVAL_CONF = 0.95                        # confidence level of the intervals over the test seeds
EVAL_METRICS = ("fa_cell_days", "detect_route_never", "repair_never")    # route cells, lower is better; these decide the exit rule

# ---------------- Phase 5: prediction, Chicago data (script 23; design written 17 Dec 2026) ----------------
CHICAGO_RAW = RAW / "chicago"           # one file per dataset and month; not in Git, re-fetched by script 23
CHICAGO_API = "https://data.cityofchicago.org/resource/"      # Socrata SODA 2, no key needed (optional app token in the
                                                              # environment variable CHICAGO_APP_TOKEN for a higher rate limit)
CHICAGO_IDS = {"patched": "wqdh-9gek", "311_old": "7as2-ds3y", "311_new": "v6vf-nfxy"}
CHICAGO_311_NEW_CODE = "PHF"            # 311 type "Pothole in Street Complaint" in the dataset after 2018
# First and last month downloaded for each dataset. First months [Measured from API aggregates, 17 Dec 2026]: earliest rows
# 311_old 2009-01-12, patched 2018-03-11, 311_new 2018-07 (a few legacy rows before the new system). 311_old ends 2018-12-18.
# The last month is fixed (the data keeps growing), so a rerun gives the same table.
CHICAGO_MONTHS = {"311_old": ("2009-01", "2018-12"), "311_new": ("2018-07", "2026-11"), "patched": ("2018-03", "2026-11")}
CHICAGO_PAGE_ROWS = 5000                # rows per request (the server times out on big requests)
CHICAGO_TIMEOUT_S = 90
CHICAGO_BOX = (41.60, 42.10, -87.95, -87.50)    # [Assumed] lat min, lat max, lon min, lon max around the city of Chicago
CHICAGO_LOW_MONTH_RATIO = 0.25          # [Assumed] a month is flagged as under-covered when its report count is below this share of the
                                        # median of the previous 12 unflagged months
CHICAGO_UNIVERSE_YEARS = (2012, 2020)   # years whose reported cells form the panel (the training years of the design)
CHICAGO_PANEL_FIRST_MONTH = "2011-01"   # [Measured, script 23, 17 Dec 2026] the old 311 file holds 3 rows in 2009 and 551 in 2010 (first real month
                                        # 2010-12, 390 rows; 2011-01 has 5,942): the panel and the empty-month check start here
CHICAGO_GAP_MONTHS = ("2018-12", "2019-01")   # [Measured, script 23] the old file ends 2018-12-18 and the new one is thin until February 2019:
                                        # 12 reports per day after the 18th against 65 before it, and 611 in January 2019 against 3,280 to 5,463 in
                                        # the other Januaries 2016 to 2021. Never a target month; empty (not zero) in history features

# ---------------- Phase 5: split, metrics and weather (constants approved by Joel 17 Dec 2026; script 25 onward) ----------------
TRAIN_END = "2020-12"                   # last training month; training rows need a target month up to here (2012 to 2020, design section 5)
VAL_YEAR = 2021                         # settings and thresholds are chosen on this year
TEST_YEARS = (2022, 2024)               # scored ONCE (first and last year)
TRANSFER_H3_RES = 7                     # about 5.2 sq km; Chicago cells at this size are compared with Bengaluru wards
TOP_K = 0.10                            # top-10% hit rate: share of next month's reports in the 10% of cells ranked highest
HEAVY_RAIN_MM = 25.0                    # [Assumed] a heavy-rain day has at least this much rain (rain_sum in Chicago, ward-mean in Bengaluru)
BOOTSTRAP_N = 1000                      # block bootstrap resamples over test months

WEATHER_RAW = RAW / "weather"           # saved weather downloads, not in Git, re-fetched by script 25
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"   # Open-Meteo historical archive, CC BY 4.0, non-commercial use
OPEN_METEO_MODEL = "era5"               # pinned, so a rerun gives the same values (reanalysis, 0.25 degree)
CHICAGO_WEATHER_POINT = (41.88, -87.63)     # [Assumed] one point near the Loop; the city is about 0.3 degrees across, one ERA5 square
CHICAGO_WEATHER_TZ = "America/Chicago"      # daily values by local day
IMD_DIR = RAW / "imd"                   # IMD 0.25 degree daily rainfall, one file per year (imdlib), not in Git
IMD_YEARS = (COMPLAINT_YEARS[0] - 1, COMPLAINT_YEARS[1])    # 2019 to 2024: one earlier year for last-month and last-year rain features

# ---------------- Phase 6: Decide, inputs (script 31; design decided 17 Dec 2026) ----------------
# Constants for the later Phase 6 scripts (fuzzy spread, budgets, crews, exit thresholds) are added with those scripts.
TIER4_SEVERITY_VALUE = {40: 0.25, 75: 0.50, 100: 0.75, 150: 1.00}   # [Assumed] severity S from the Fix My Street repair class (depth in mm
                                        # the repair is made for: 40, 75, 100, 150); equal steps, highest class = 1
TIER4_ROAD_VALUE = {"arterial": 1.00, "sub_arterial": 0.67, "other": 0.33}   # [Assumed] traffic stand-in T from the road class
FMS_ROAD_CLASS = {"Arterial Road": "arterial", "Sub-Arterial Road": "sub_arterial", "Others": "other"}   # BBMP's own road type
                                        # written in each Fix My Street record [Measured labels]; same three classes as geo.highway_class
TIER4_SNAP_MAX_M = 30.0                 # [Assumed] a pothole farther than this from the nearest OSM road piece midpoint is flagged (check only)
TIER4_COST_PCTL = 99                    # [Assumed] repair costs above this percentile are flagged as outliers (the central run leaves them out)
CONF_SEEDS = tuple(range(1, 21))        # 20 draws of the detection confidence C; every method uses the same draw in a run
TIER4_TRACKS = RESULTS / "phase2_06_run2" / "tracks_06.csv"      # script 06 run 2 tracks: C is drawn from the best box confidence of
                                        # tracks tha    t matched a sure labelled pothole
TIER4_DIR = PROCESSED / "decide"        # Phase 6 inputs and outputs, not in Git

# ---------------- Phase 6: Decide, crash data and harm input (script 31b) ----------------
BTP_DIR = RAW / "btp"
BTP_CRASH_FILES = ("banglore traffic road crashes data 2018-2020.csv", "banglore traffic road crashes data 2020-2022.csv")
BTP_KML = "Bengaluru - Traffic Police Jurisdictions. pre 2022.kml"
BTP_STATION_MAP = REFERENCE / "btp_station_map.csv"
CRASH_YEARS = (2018, 2021)
CRASH_MATCH_MIN = 0.95
STATION_INSIDE_MIN = 0.80

# ---------------- Phase 6: Decide, rankings (script 32) ----------------
FUZZY_SPREAD = 1.0
SAME_LIST_OVERLAP = 0.80
TIER4_BOOT_SEED = 32
FMS_DONE_STATUS = ("Work Done", "Work Done with Addendum", "Resolved", "Resolved with Addendum", "Resolved with modified Addendum", "Closed")

# ---------------- Phase 6: Decide, scheduling (script 33) ----------------
BUDGET_SHARES = (0.10, 0.25, 0.50)
BUDGET_CENTRAL = 0.25
CREW_CAPACITY = (1000, 2000, 4000)
CREW_CENTRAL = 2000
OR_MIN_GAIN = 0.05
OR_GREEDY_GAIN = 0.01
CPSAT_TIME_S = 120
SCORE_SCALE = 1000
DEEP_REPAIR_MM = (100, 150)

# ---------------- Phase 7: Fairness, ward table (script 35) ----------------
FAIR_DIR = PROCESSED / "fairness"
FAIR_PRED_FIRST_MONTH = "2023-01"
FAIR_NEIGHBOUR_GAP_M = 2.0
FAIR_SCHEDULERS = ("ranked_list", "greedy_per_rupee", "OR_Tools_CP_SAT")
FAIR_BUS_DAY_COLUMN = "T_wd"

# ---------------- Phase 7: Fairness, measured gaps (script 36) ----------------
FAIR_PRIMARY_TRAIT = "sc_st_share"
FAIR_TRAITS = ("sc_st_share", "literate_share", "density_per_km2", "population")
FAIR_DISADVANTAGED_HIGH = {"sc_st_share": True, "literate_share": False, "density_per_km2": None, "population": None}
FAIR_MEASURES_MAIN = ("complaints_per_road_km", "underreport_ratio", "road_spend_per_road_km_rs", "bus_covered_share")
FAIR_MEASURES_SECOND = ("complaints_per_1000", "road_spend_per_person_rs", "fms_per_road_km", "bus_trips_mean")
FAIR_MEASURES_DESCRIPTIVE = ("repaired_share_ranked_list", "repaired_share_greedy_per_rupee", "repaired_share_OR_Tools_CP_SAT")
FAIR_QUANTILES = 5
FAIR_BOOT_SEED = 36
MORAN_PERM = 999

# ---------------- Phase 7: Fairness, simulated complaint channel (script 37) ----------------
FAIR_PLACEMENTS = ("P2", "P1")
FAIR_COMPLAINT_YEARS = (2020, 2021, 2022, 2023, 2024)
COMPLAINT_DUP_SHARE = 1.0
COMPLAINT_CALIB_TOL = 0.10
COMPLAINT_CALIB_SHARE = 0.95
COMPLAINT_CALIB_SPEARMAN = 0.95
COMPLAINT_DUP_SWEEP = (0.5,)
COMPLAINT_NOISE_Z = 3.0

# ---------------- Phase 7: Fairness, sensing modes and fixes (script 38) ----------------
FAIR_MODES = ("C0", "F0", "F1", "F2", "F3", "F4")
RECHECK_CELLS_PER_DAY = 20
COMPLAINT_LR = 20.0
FAIR_PRIOR_MIN = 0.02
FAIR_PRIOR_MAX = 0.45
FAIR_PRED_COLUMN = "pred_chicago_count"
FAIR_VAN_FA_RULE = "bus_like"

FAIR_KNOWN_RULE = "before_repair"
FAIR_COVERAGE_MEASURE = "bus_covered_share"
FAIR_FIX_KNOWN_GUARD = 0.01
FAIR_FIX_FA_GUARD = 0.10
FAIR_SENS_FA = (0.35, 1.0)
FAIR_VAN_SWEEP = (10, 40)
COMPLAINT_LR_SWEEP = (5.0, 100.0)
FAIR_SENS_COMPLAINT_YEARS = (2022,)
FAIR_SENS_PRED_COLUMN = "pred_mean12_count"

UTM_CHENNAI = 32644
CHENNAI_PLACE = "Chennai, Tamil Nadu, India"
CHENNAI_AREA_SQKM = (350.0, 520.0)
CHENNAI_MARGIN_DEG = 0.01
CHENNAI_GTFS_URL = "https://raw.githubusercontent.com/ungalsoththu/ChennaiGTFS/main/data/mtc-gtfs.zip"
CHENNAI_GTFS_SHA256 = "e4e3d8301b8cf4661c317377f10d3a6c3aa8718fa73580ad97ec22957c7e3539"
CHENNAI_GTFS_ZIP = RAW / "chennai_mtc_gtfs.zip"
CHENNAI_SNAP_M = 250.0
CHENNAI_SNAP_SWEEP = (100.0, 500.0)
CHENNAI_CIRCUITY = 3.0
CHENNAI_CIRCUITY_SWEEP = (2.0, 5.0)
CHENNAI_CIRCUITY_ADD_M = 500.0
CHENNAI_BLOCK_RES = 8

RS_DEMO_SESSION = 101
RS_DEMO_CLIPS = ("T2", "T1")
RS_DEMO_VIDEO_DIR = RAW / "roadsens4m" / "video" / "101"
RS_DEMO_BOXES = PROCESSED / "roadsens4m_check" / "06e" / "phase2_06e"
RS_DEMO_SCORES = RESULTS / "phase2_06_run2"
RS_DEMO_DIR = PROCESSED / "demo" / "roadsens_clips"
RS_DEMO_BAND = (0.38, 0.83)
RS_DEMO_FRAME = (2160, 3840)
RS_DEMO_TIME_TOL_S = 0.002
RS_DEMO_SPEEDS = (0.5, 1, 2)
RS_ROUTE_GPS_DIR = PROCESSED / "roadsens4m_check" / "unpacked" / "combined" / "Combined CSV with GIS and Weather Data" / "Road Anomalies" / "Road Anomalies"
RS_ROUTE_TRACKS = RESULTS / "phase3_12_tracks"
RS_ROUTE_ROADS = PROCESSED / "demo" / "rajshahi_osm_roads.csv.gz"
RS_ROUTE_RESULTS = RESULTS / "phase8_49_bangladesh"
RS_ROUTE_FIX_STEP_S = 1.0

CMP_RESULTS = RESULTS / "phase8_50_minor_vs_major"
CMP_BEFORE_DAYS = 20
CMP_AFTER_DAYS = 40

CHK_RESULTS = RESULTS / "phase8_51_checks"
CHK_CLOSE_DAYS = (0, 14, 30)
CHK_BLOCKS = (15, 25, 40)
FAIR_SEEDS = tuple(range(221, 241))
FAIR_THRESHOLDS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0)
FAIR_CLEAR = (1, 2, 5, 10, 20)
FAIR_DAYS = (3, 7, 14, 30)
FAIR_SHARES = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9)
FAIR_LEAST = (1, 2, 3, 4, 6, 8)
FAIR_FINE_DAYS = (3, 5, 7, 10, 14, 21, 30)
FAIR_FINE_SHARES = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9)
FAIR_FINE_LEAST = (1, 2, 3, 4, 5, 6, 8)
FAIR_TOL = 0.10
FAIR_MAX_NEVER = 0.90
FAIR_MARGINS = dict(fa_cell_days=0.10, detect_route_never=0.05, repair_never=0.05, unflagged_share=0.05)
FAIR_HIDDEN = 13 / 68
FAIR_ROUGH = (0.2, 0.4, 0.6, 0.8)
FAIR_BELIEFS = (0.5, 2.0)
FAIR_RESULTS = RESULTS / "phase9_60_fair_baselines"
RATE_SEEDS = tuple(range(241, 261))
RATE_PAIRS = dict(main=(36 / 58, 6.709711223348328), low=(36 / 58, 2.901619069433059), merged=(33 / 58, 4.473140815565552))
RATE_HIDDEN = 5 / 58
RATE_FIXED_SHARES = (0.0, 0.5, 1.0)
RATE_FIXED_MAIN = 0.5
RATE_LIMIT_SHARES = (0.05, 0.1, 0.2, 0.3)
RATE_FIXED_P = 36 / 58
RATE_FIXED_STREAM = 97
RATE_BUDGETS = (0.05, 0.10, 0.20)
RATE_BUDGET_MAIN = 0.10
RATE_USEFUL_FOUND = 0.50
RATE_USEFUL_TOL = 0.10
RATE_MAP_GRID = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.985, 0.989, 0.99)
RATE_EXTRA_SHARES = (0.95, 1.0)
RATE_THRESHOLDS = (32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0)
RATE_BELIEFS = dict(alarms_low=dict(map_fa=2.901619069433059), alarms_high=dict(map_fa=12.816903298237566), hits_low=dict(map_d=0.5116149870801034), hits_high=dict(map_d=0.75))
RATE_RESULTS = RESULTS / "phase9_61_real_rates"

SIM_SEEDS_NEW = tuple(range(201, 221))
MISS_SHARES = (0.0, 0.2, 28 / 68, 0.51)
MISS_LAYOUTS = ("P2", "P1")
MISS_STREAM = 99
MISS_RESULTS = RESULTS / "phase9_52_repeated_misses"
ROUGH_SHARES = (0.0, 0.05, 0.1, 0.2, 0.4)
ROUGH_VERSIONS = ("patched_smooth", "stays_rough")
ROUGH_FA_PER_KM = 14.3
ROUGH_STREAM = 98
ROUGH_RESULTS = RESULTS / "phase9_53_rough_roads"

UTM_CHICAGO = 32616
CHICAGO_TRUTH_MONTHS = ("2020-07", "2024-12")
CHICAGO_TRUTH_FILE = PROCESSED / "chicago" / "truth_potholes_55.csv.gz"
CHICAGO_TRUTH_RESULTS = RESULTS / "phase9_55_chicago_truth"
CHICAGO_TRUTH_MIN_OPEN_DAYS = 1.0
CHICAGO_TRUTH_INSTANT_HOURS = 1.0
CHICAGO_TRUTH_MIN_POTHOLES = 5000
CHICAGO_SNAP_REPORT_M = (25.0, 50.0)
CHICAGO_LONG_OPEN_DAYS = 90.0
CHICAGO_SHORT_CAP_DAYS = 30.0
CHICAGO_PATCH_BINS = (1.0, 7.0, 30.0, 90.0, 180.0)
CHICAGO_PATCH_DROP = 0.80
CHICAGO_TIE_GAP_M = 10.0
CHICAGO_BATCH_WINDOW = 29
CHICAGO_BATCH_RATIO = 2.0
CHICAGO_BATCH_MIN_CLOSINGS = 30
CHICAGO_BATCH_LONG_SHARE = 0.25
CHICAGO_PATCH_WITHIN_M = 50.0
CHICAGO_PATCH_WITHIN_DAYS = 3.0
CHICAGO_PATCH_SAME_S = 1.0
CHICAGO_PATCH_SEED = 55

CHICAGO_BUS_CACHE = RAW / "osm_cache_chicago_bus"
CHICAGO_BUS_DIR = PROCESSED / "chicago" / "bus"
CHICAGO_BUS_RESULTS = RESULTS / "phase9_56_chicago_bus"
CHICAGO_BUS_OVERPASS = ("https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter")
CHICAGO_BUS_MAP_URL = "https://download.geofabrik.de/north-america/us/illinois-latest.osm.pbf"
CHICAGO_BUS_TIMEOUT_S = 300
CHICAGO_BUS_CHUNK = 40
CHICAGO_BUS_PAUSE_S = 10.0
CHICAGO_BUS_NAMES = ("chicago transit authority", "cta")
CHICAGO_BUS_MIN_REFS = 100
CHICAGO_BUS_EXPECTED_REFS = (120, 130)
CHICAGO_BUS_SLOTS = 100
CHICAGO_BUS_PASSES_SWEEP = (1, 3, 5, 10)
CHICAGO_BUS_PASSES = 5
CHICAGO_BUS_MAX_CAPPED = 0.40
CHICAGO_BUS_MAX_LOST = 0.05

RW_WINDOWS = REFERENCE / "random_windows.csv"
RW_LABELS = REFERENCE / "random_labels.csv"
RW_SESSIONS = (88, 89, 91, 92, 93, 95, 96, 100, 102, 103)
RW_RESERVED = (94, 98)
RW_TOTAL_S = 720.0
RW_FIRST_LENGTH_S = 60.0
RW_LENGTH_STEP_S = 5.0
RW_WINDOW_S = 30.0
RW_GAP_S = 5.0
RW_END_MARGIN_S = 1.0
RW_GRID_S = 0.5
RW_CONTEXT_S = 3.0
RW_SEED = 42
RZ_URL = "https://qucloud-my.sharepoint.com/:u:/g/personal/amitk_qu_edu_qa/IQBVJwCi-hekR6iDmM-82WSzAS8GA45xCcF7OjYBSw2DBzI?e=MN7DP6"
RZ_SIZE = 17_636_837_342
RZ_ENTRIES = 1617
RZ_VIDEOS = 81
RZ_SESSIONS = (63, 38, 44)
RZ_SAME_RECORDING = ((30, 31), (45, 78), (46, 47, 68, 79))
RZ_VIDEO_DIR = RAW / "roadsens4m" / "video"
RZ_RESULTS = RESULTS / "phase8_58_sessions"
RZ_EVENTS = PROCESSED / "roadsens4m_check" / "events.csv"
RZ_SHEETS = PROCESSED / "roadsens4m_check" / "58"
RZ_LABELS = REFERENCE / "session_potholes.csv"
RZ_BEFORE_S = 2.0
RZ_AFTER_S = 0.5
RZ_BUMPS = 3
RZ_BUMP_S = 1.5
RZ_BAND = (0.38, 0.83)
RZ_STOP_BELOW = 10
RO_BOXES = PROCESSED / "roadsens4m_check" / "11" / "phase3_11"
RO_RESULTS = RESULTS / "phase8_59_ordinary_roads"
RO_CLIP_RESULTS = RESULTS / "phase2_06_run2"
RO_TEST_CLIPS = ("X1", "X2", "X3", "X4", "X5", "X6", "G1")
RO_SETTING = "inside filter + any third"
RO_TOL_S = 0.25
RO_MERGE_BOX_SHARE = 0.5
RO_MERGE_FRAME_SHARE = 0.5
RO_MIN_BOXES = 3
RO_BOOT_RUNS = 10_000
RO_BOOT_SEED = 42
RO_CONF = 0.95

PVS_RAW = RAW / "pvs"
DEMO_DIR = PROCESSED / "demo"
DEMO_RESULTS = RESULTS / "phase8_42_demo_files"
DEMO_DRIVE = 3
DEMO_EXTRA_DRIVES = (6, 9)
PVS_SHIFT_S = {3: 65.26, 6: 9.81, 9: 7.65}
PVS_DRIVE_LENGTH_S = {3: 1058.1, 6: 962.8, 9: 915.5}
PVS_LENGTH_TOL_S = 0.1
DEMO_FFPROBE_TOL_S = 0.001
DEMO_GPS_MAX_GAP_S = 2.0
DEMO_OUTSIDE_GPS_MAX_S = 10.0
DEMO_SPEED_RATIO_RANGE = (0.8, 1.25)
DEMO_ROUTE_WITHIN_M = 30.0
DEMO_ROUTE_SHARE = 0.90
PVS_SENSOR_STEP_S = 0.01
DEMO_FRAME_STRIDE = 1
DEMO_CROP = (0.14, 0.70)
DEMO_IMGSZ = 640
DEMO_SPEED_STRIDES = (1, 2)
DEMO_SPEED_FRAMES = 500
DEMO_SPEED_WARMUP = 20
DEMO_SPEED_START_FRAME = 8000
DEMO_SPEED_RESULTS = RESULTS / "phase8_43_laptop_speed"
YOLO11S_WEIGHTS = ROOT / "models" / "yolo11s" / "best.pt"
YOLO11S_SHA_PREFIX = "1a7dff2e2b086ad0"
YOLOV8S_SHA_PREFIX = "8031a5df"
DEMO_RESULTS_45 = RESULTS / "phase8_45_demo"
DEMO_ROADS = DEMO_DIR / "pvs_osm_roads.csv.gz"
DEMO_ROADS_META = DEMO_DIR / "pvs_osm_roads.json"
DEMO_OSM_MARGIN_DEG = 0.01
DEMO_TRACK_MAX_LOST = 30
DEMO_TRACK_INSIDE = 0.7
DEMO_POS_RULE = "last_frame"
DEMO_S_GRADE = "Medium"
DEMO_COST_RS = 1412
DASH_DIR = PROCESSED / "dashboard"
DASH_RESULTS = RESULTS / "phase8_46_bundle"
DASH_SEED = 101
DASH_PLACEMENT = "P2"
DASH_SIMPLIFY_DEG = 0.0001
DASH_COORD_DECIMALS = 5
DASH_POST_DECIMALS = 4
DASH_BOX_MARGIN_DEG = 0.02
DASH_APP_PORT = 8599
DASH_VISUAL_DIR = RESULTS / "phase8_47_visual"
DASH_VISUAL_WIDTHS = (1440, 1920)
DASH_MAX_HUES = 3
DEMO_VIDEO_NAME = "video_environment.mp4"
DEMO_DISPLAY_W = 960
DEMO_REFRESH_S = 1.0
DEMO_SHOW_FPS = 12
DEMO_PLAY_SPEEDS = (1, 2, 4, 8)
