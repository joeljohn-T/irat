# IRAT: Fair, Self-Updating Road Damage Mapping

Major project extending the Intelligent Road Quality Assessment System.

City vehicles with cameras could replace citizen complaints as the way potholes are found. This project builds that system as working software and asks whether it treats every area fairly.

**Detect** damage in road video → keep a **map** that updates itself → **predict** new potholes → **decide** repairs within a budget → check **fairness** across Bengaluru's 198 wards.

- Real: software, detection tests, complaint, spending and census data
- Simulated: the bus fleet and repair crews, on Bengaluru's real roads and bus routes

## Setup
Needs Python 3.10 or newer. Run from this folder:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts/00_check_setup.py
.venv\Scripts\python scripts/01_get_data.py
.venv\Scripts\python scripts/02_build_ward_table.py
.venv\Scripts\python -m pytest -q
```

Scripts in `scripts/kaggle` run on Kaggle. Each one explains how at the top.

## Data credits
BBMP citizen grievances by Vonter (ODbL). Ward map and 2011 census counts by suvajit/opendata (CC BY-SA 3.0). Fix My Street and work orders from BBMP via OpenCity (public domain). Road network © OpenStreetMap contributors.
