# IRAT: Fair, Self-Updating Road Damage Mapping

A working prototype that finds potholes in road video, keeps a city map of them, predicts where reports will come next, plans repairs within a budget, and checks whether any ward is left out. It extends an earlier three-tier project, the Intelligent Road Quality Assessment System.

Bengaluru is the main city. Chicago is used only to train and test the prediction.

| Part | What it does |
|---|---|
| Detect | YOLO11s finds potholes in video, and tracking counts each one once |
| Map | Each small cell of the city holds a belief that it has a pothole. A sighting raises it, a pass that sees nothing lowers it |
| Predict | A model ranks areas by the pothole reports expected next month |
| Decide | Potholes are ranked, then a solver picks repairs that fit the money and the crews |
| Fairness | Each way of finding potholes is compared across Bengaluru's 198 wards |

## What is real and what is simulated
- **Real:** the software, the detection tests on road video, and the complaint, spending, crash and census data.
- **Simulated:** the bus passes, the repair crews, and the potholes in the map and fairness studies, on Bengaluru's real roads and published bus routes.

Every result is labelled Measured, Simulated or Assumed.

## Main results

| Result | Label |
|---|---|
| On ordinary roads one drive past finds 62% of the clear potholes. Boxes at random moments would match 32% | Measured |
| False alarms: 0.7 per km on good roads, 12.1 per km on worn roads | Measured |
| With half of the bus roads worn and 200 photo checks a day, the map flags 70% of the days a cell holds a pothole and 7% of the days it does not. If one spot in ten always fools the checker, the 7% becomes 14.5% and the map fails its limit | Simulated |
| On the same budget, the repair plan scores 23% more than a ranked list that ignores cost. A simple cost rule does almost as well as the solver | Simulated |
| Whether bus cameras close the gap that complaints leave between wards depends on where the potholes are: yes for one placement, inconclusive for the other | Simulated |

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

Scripts are numbered in the order they run. Those in `scripts/kaggle` run on Kaggle.

## Folders

| Folder | What is in it |
|---|---|
| `irat` | Shared code. `config.py` holds the main paths and constants |
| `scripts` | Numbered steps |
| `tests` | Checks for the formulas, joins and pages |
| `app` | The Streamlit dashboard |
| `data/raw`, `data/reference` | Small source files, hand labels and the ward name table |
| `results` | Tables and summaries from each step |
| `baseline_minor` | Frozen results of the earlier project |

## Not included
Model weights, road videos, video frames and large downloads are left out because of their size or their licence. The dashboard needs files that the earlier scripts build, so it does not run from a fresh copy alone.

## Data, licences and credits

| Dataset | Licence or terms | Used for |
|---|---|---|
| [RDD2022](https://doi.org/10.6084/m9.figshare.21431547) road images | CC BY-SA 4.0 followed; the DOI record says CC BY 4.0 | Training and testing the detectors |
| [PothRGBD](https://github.com/ymyurdakul/PData) close-up photos with depth | MIT (Kaggle); CC BY 4.0 (IEEE DataPort) | Pothole depth against size |
| [CARD](https://huggingface.co/CARD-Data), German roads | CC BY 4.0; no military or surveillance use | Pothole depth against size |
| [RoadSens-4M](https://doi.org/10.6084/m9.figshare.30341143) | CC BY 4.0 (dataset record); videos hosted separately by the authors | Tracking and fusion tests, demo pages |
| [PVS](https://www.kaggle.com/datasets/jefmenegazzo/pvs-passive-vehicular-sensors-datasets) | CC BY-NC-ND 4.0 | Sensor tests and an early software test; no PVS video or sensor files are included |
| [OpenStreetMap](https://www.openstreetmap.org/copyright) | ODbL | Road lines and road class; Chicago bus routes |
| [BMTC bus routes](https://github.com/Vonter/bmtc-gtfs) by Vonter | ODbL 1.0 | Bus coverage; a timetable, not real runs |
| [BBMP citizen grievances](https://github.com/Vonter/bbmp-citizen-grievances) by Vonter | ODbL | Complaints per ward |
| BBMP Fix My Street, from OpenCity (cleaned, no names or phone numbers) | Public domain | Pothole sizes, costs and ward counts |
| BBMP work orders 2018 to 2023, from OpenCity | Public domain | Road spending per ward |
| Bengaluru Traffic Police crash data, from OpenCity | Public domain | Harm score |
| [Ward map and 2011 census](https://github.com/suvajit/opendata) by suvajit | CC BY-SA 3.0 | Population, SC/ST share, literacy, ward outlines |
| [Chicago Potholes Patched](https://data.cityofchicago.org/d/wqdh-9gek), 311 [to 2018](https://data.cityofchicago.org/d/7as2-ds3y) and [after](https://data.cityofchicago.org/d/v6vf-nfxy) | [City of Chicago Data Terms of Use](https://www.chicago.gov/city/en/narr/foia/data_disclaimer.html) | Training and testing the prediction |
| [Open-Meteo](https://open-meteo.com/) | CC BY 4.0 | Chicago weather |
| [IMD gridded rainfall](https://imdpune.gov.in), 0.25 degree | Free download for research use | Bengaluru ward rain |

**Papers and owners to credit**
- Arya et al. (2024), RDD2022, Geoscience Data Journal 11(4), 846 to 862, doi 10.1002/gdj3.260.
- Yurdakul and Tasdemir (2025), PothRGBD, arXiv 2505.04207.
- CARD (2026), arXiv 2605.05014.
- Khandakar et al., RoadSens-4M Dataset, figshare, doi 10.6084/m9.figshare.30341143.v3. The pothole marks were added for this project.
- Pai et al. (2014), Mausam 65(1), 1 to 18. Rainfall data: India Meteorological Department, Pune.
- Road and bus route data © OpenStreetMap contributors.
- Fonts in `app/static`: Space Grotesk, IBM Plex Sans and IBM Plex Mono, SIL Open Font License.

**City of Chicago notice.** This site provides applications using data that has been modified for use from its original source, www.cityofchicago.org, the official website of the City of Chicago. The City of Chicago makes no claims as to the content, accuracy, timeliness, or completeness of any of the data provided at this site. The data provided at this site is subject to change at any time. It is understood that the data provided at this site is being used at one's own risk.
