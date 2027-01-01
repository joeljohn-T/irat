# IRAT: Intelligent Road Quality Assessment

IRAT finds potholes in road video, keeps a map of them for a whole city, predicts where the next complaints will come from, plans repairs within a budget, and checks whether any part of the city is left out.

Bengaluru is the main city. Chicago is used to train and test the prediction. IRAT extends an earlier three-tier project, the Intelligent Road Quality Assessment System.

By Joel John Thottungal. B.Tech Computer Science major project, 2026.

![City map page: which cells of Bengaluru the bus cameras flag on one day](images/city_map.png)

*The first version of the map on one day of a simulated year, with false alarms at the good-road level.*

## How it works

```mermaid
flowchart LR
    V["Road video"] --> D["1 Detect<br>YOLO11s and tracking"]
    D --> M["2 Map<br>belief per city cell"]
    C["Complaint and weather history"] --> P["3 Predict<br>next month's complaints"]
    M --> R["4 Decide<br>ranking and repair plan"]
    P -. where to look next .-> M
    M --> F["5 Fairness<br>who gets missed"]
    R --> F
```

| Part | What it does | Main tools |
|---|---|---|
| 1 Detect | Finds potholes in every frame, and tracking counts each one once | YOLO11s, RT-DETR, ByteTrack-style tracker |
| 2 Map | Splits the city into H3 cells. A sighting raises a cell's belief that it holds a pothole, and a pass that sees nothing lowers it | Bayesian updating, H3, OpenStreetMap, bus routes |
| 3 Predict | Ranks areas by the complaints expected next month | LightGBM, GraphSAGE, weather data |
| 4 Decide | Ranks potholes, then picks repairs that fit the money and the crews | AHP, fuzzy AHP, TOPSIS, OR-Tools CP-SAT |
| 5 Fairness | Compares how many potholes each method finds in each of 198 wards | Bootstrap intervals, rank correlation |

## Results

Every result has a label. **Measured** means computed from real data. **Simulated** means computed in a simulated year on real roads and real bus routes. **Assumed** means an input that was chosen, not measured.

### 1 Detect

| Result | Label |
|---|---|
| mAP@0.5 on 772 test images: YOLOv8s 45.6, YOLO11s 45.8, RT-DETR-l 47.3. **These scores are likely too high for new roads:** at least 63% of the test images (487 of 772) show a stretch of road that is also in training | Measured |
| Training on road that is also in the test images raises mAP@0.5 by about 2.5 points (95% interval 0.3 to 4.8). Training sets with and without such images, 3,522 images each, were compared in two runs. The gain is clear only for alligator cracks, and no gain was found for potholes | Measured |
| About 7% to 14% of the validation labels are wrong. In 120 random photos, 8 of 110 labels were wrong, 5 damaged places had no label and 28 labels could not be judged from the photo. A separate blind check gave the 14% | Measured by eye, one judge, no second check |
| YOLO11s was chosen for its speed: 54 images a second against 14 for RT-DETR-l on a Tesla T4 | Measured |
| On ordinary roads, one drive past finds 62% of the clear potholes (36 of 58). Boxes at random moments would match 32% | Measured |
| False alarms: 0.7 per km on good roads, 12.1 per km on worn roads | Measured |
| On six one-minute clips of bad road, 1,230 boxes became 104 tracks. They caught 33 of the 68 clear potholes | Measured |
| Adding the phone's motion sensor to the camera gave no gain: F1 0.36 with it, 0.36 without | Measured |
| In close-up photos, wider potholes are deeper (rank correlation 0.72). In dashcam video no link was found between size and depth | Measured, close-up focal length Assumed |

### 2 Map

| Result | Label |
|---|---|
| On good roads, with every method set to the same false alarm level, the map never finds 10% of the potholes on bus routes, the earlier project's zone method 55%. A simple rule that counts recent passes does about as well as the map | Simulated |
| With half of the bus roads worn and 200 photo checks a day, the map flags 70% of the days a cell holds a pothole and 7% of the days it does not. A rule that only knows road length finds 41% | Simulated |
| On real Chicago pothole records from 2022 to 2024, with 100 photo checks a day, it finds 60% to 63% of the pothole days with 4% to 5% false flags | Simulated bus passes on real records |

The last two results hold if the photo checker's mistakes are random. If one spot in ten always fools the checker, the 7% becomes 14.5% and the map fails its 10% limit.

### 3 Predict

| Result | Label |
|---|---|
| Chicago, 2022 to 2024: boosted trees score 0.61 against 0.50 for a 12-month average. A simple seasonal rule also scores 0.61 (average precision) | Measured |
| The Chicago model ranks Bengaluru's wards with no Bengaluru training: 0.58 against 0.49 for last month's count. A 12-month average scores 0.59 (rank correlation) | Measured |

### 4 Decide

| Result | Label |
|---|---|
| On the same budget, the plan repairs 2,000 potholes instead of 1,536 and scores 23% more than a ranked list that ignores cost | Simulated |
| A simple rule that takes cost off the score gets within 0.03% of the solver, so the gain comes from counting the cost | Simulated |

### 5 Fairness

| Result | Label |
|---|---|
| Bus routes pass 99% of main road length, 75% of medium roads and 8% of small roads | Measured on published routes |
| Wards with a higher SC/ST share complain less about the potholes they have. The fifth of wards with the highest share made on average 61% fewer complaints per pothole on the city's list than the fifth with the lowest (ratio 0.39, 95% interval 0.21 to 0.60). Adding up all potholes instead of averaging the wards gives 51% fewer | Measured |
| Complaints reveal 5% of potholes before repair. Bus cameras with 200 photo checks a day confirm 15% to 16% at their own spot | Simulated |
| Complaints leave a gap between wards. Whether bus cameras close it depends on where the potholes are: yes in one layout, not clear in the other | Simulated |

![Decide page: a budget, a crew limit and the repairs each method makes](images/decide.png)

## What to keep in mind
- The software, detection tests, complaints, repair costs and census data are real. The bus passes, the crews and the potholes on the city map are simulated.
- The detector's train, validation and test images were split at random. No image file is in two parts, but many test images show road that is also in training, as noted beside the mAP scores. A test made after the scores were known put the gain at about 2.5 points. It used smaller training sets, so it must not be subtracted from the scores above.
- The drive-past, false alarm and tracking results come from a different dataset, road video from Bangladesh, so that overlap does not affect them.
- The repair plan is a test on the city's 2022 pothole list. The city had already marked 34% of the picked potholes as done.
- The gap in complaints between wards is measured against the city's 2022 pothole list, which was not equally thorough everywhere. Per 1,000 residents, no gap was found. Neighbouring wards are alike, so the interval is probably too narrow.
- The prediction is about complaints, not potholes. Places that complain less look better than they are.

## Run the dashboard

Needs Python 3.11 or newer. In Command Prompt on Windows:

```bat
git clone https://github.com/joeljohn-T/irat.git
cd irat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r app/requirements.txt
python -m streamlit run app/dashboard.py
```

On Linux or macOS, use `source .venv/bin/activate`. If the browser does not open by itself, go to http://localhost:8501.

The dashboard opens from a fresh copy, with its data in `data/dashboard`. Eight of its nine pages work in full. "Watch it find potholes" shows its test results without the video player, because the road videos are not in this repository.

## Run the tests

```bat
python -m pip install -r requirements.txt
python -m pytest -q
```

This installs everything the scripts use, PyTorch included, so it is a large download. Tests that need raw or built data are skipped in a fresh copy. One test file checks the main numbers above against the files in `results`.

## Folders

| Folder | What is in it |
|---|---|
| `irat` | Shared code: tracking, simulator, map, prediction, ranking, repair planning, fairness, dashboard helpers. `config.py` holds the main paths and constants |
| `scripts` | Numbered steps, in the order they were added |
| `scripts/kaggle` | Steps that run on Kaggle: detector training and comparison, detection on video, the graph model |
| `app` | The Streamlit dashboard |
| `tests` | Checks for the formulas, the joins, the dashboard pages and this README |
| `results` | Tables and summaries from each step |
| `data/dashboard` | Tables and map outlines the dashboard reads |
| `data/raw` | Small source files: ward map, pothole list, road spending, crash records |
| `data/reference` | Hand labels, ward names, police station names and the video clips used for testing |
| `baseline_minor` | Frozen results of the earlier project |

| Scripts | Step |
|---|---|
| `00` to `02` | Check the setup, get the data, build the ward table |
| `kaggle/03` to `05`, `71` to `73` | Retest the earlier detector, train and compare new ones, check the image split and the labels |
| `06`, `06b`, `16`, `58`, `59`, `62`, `kaggle/06a` to `06f`, `54` | Track potholes in video, measure hits and false alarms |
| `08`, `09`, `kaggle/07`, `09a` | Pothole size against real depth |
| `10` to `13b`, `68`, `kaggle/11` to `15b` | Camera with motion sensor |
| `17` to `22` | Bengaluru roads, bus routes, simulated potholes and passes, first map test |
| `52` to `57`, `60`, `61`, `63`, `67` | Harder map tests: hidden potholes, equal false alarms, measured error rates, Chicago records, photo checks, worn roads |
| `23` to `30`, `66`, `kaggle/28` | Chicago and weather data, prediction models, test on Bengaluru |
| `31` to `34` | Repair costs, crash data, rankings and repair plan |
| `35` to `40`, `64`, `70` | Fairness: ward data, measured gaps, simulated complaints, tests, bus coverage |
| `42` to `51`, `65`, `69`, `74` | Dashboard, demo drives and checks of the numbers it shows |

Road videos, model weights and large downloads are not included, because of their size or their licence. Many of the numbered scripts need those files, so they do not all run from a fresh copy.

## Data and credits

| Dataset | Licence or terms | Used for |
|---|---|---|
| [RDD2022](https://doi.org/10.6084/m9.figshare.21431547) road images | CC BY-SA 4.0 followed; the DOI record says CC BY 4.0 | Training and testing the detectors |
| [PothRGBD](https://github.com/ymyurdakul/PData) close-up photos with depth | MIT (Kaggle); CC BY 4.0 (IEEE DataPort) | Pothole depth against size |
| [CARD](https://huggingface.co/CARD-Data), German roads | CC BY 4.0; no military or surveillance use | Pothole depth against size |
| [RoadSens-4M](https://doi.org/10.6084/m9.figshare.30341143) | CC BY 4.0 (dataset record); videos hosted separately by the authors | Tracking, false alarm and motion sensor tests, demo pages |
| [PVS](https://www.kaggle.com/datasets/jefmenegazzo/pvs-passive-vehicular-sensors-datasets) | CC BY-NC-ND 4.0 | Sensor tests and an early software test; no PVS video or sensor files are included |
| [OpenStreetMap](https://www.openstreetmap.org/copyright) | ODbL | Road lines and road class; Chicago bus routes |
| [BMTC bus routes](https://github.com/Vonter/bmtc-gtfs) by Vonter | ODbL 1.0 | Bus coverage, from a timetable and not real runs |
| [BBMP citizen grievances](https://github.com/Vonter/bbmp-citizen-grievances) by Vonter | ODbL | Complaints per ward |
| BBMP Fix My Street, from OpenCity (cleaned, no names or phone numbers) | Public domain | Pothole sizes, costs and ward counts |
| BBMP work orders 2018 to 2023, from OpenCity | Public domain | Road spending per ward |
| Bengaluru Traffic Police crash data, from OpenCity | Public domain | Crash-based score |
| [Ward map and 2011 census](https://github.com/suvajit/opendata) by suvajit | CC BY-SA 3.0 | Ward outlines, residents, SC/ST share, literacy |
| [Chicago Potholes Patched](https://data.cityofchicago.org/d/wqdh-9gek), 311 [to 2018](https://data.cityofchicago.org/d/7as2-ds3y) and [after](https://data.cityofchicago.org/d/v6vf-nfxy) | [City of Chicago Data Terms of Use](https://www.chicago.gov/city/en/narr/foia/data_disclaimer.html) | Training and testing the prediction |
| [Open-Meteo](https://open-meteo.com/) | CC BY 4.0 | Chicago weather |
| [IMD gridded rainfall](https://imdpune.gov.in), 0.25 degree | Free download for research use | Bengaluru ward rain |

In `data/dashboard`, the road lines and the ward complaint counts stay under the ODbL, and the ward outlines and census figures under CC BY-SA 3.0.

- Arya et al. (2024), RDD2022, Geoscience Data Journal 11(4), 846 to 862, doi 10.1002/gdj3.260.
- Yurdakul and Tasdemir (2025), PothRGBD, arXiv 2505.04207.
- CARD (2026), arXiv 2605.05014.
- Khandakar et al., RoadSens-4M Dataset, figshare, doi 10.6084/m9.figshare.30341143.v3. The pothole marks were added for this project.
- Pai et al. (2014), Mausam 65(1), 1 to 18. Rainfall data: India Meteorological Department, Pune.
- Road and bus route data © OpenStreetMap contributors.
- Fonts in `app/static`: Space Grotesk, IBM Plex Sans and IBM Plex Mono, SIL Open Font License.

**City of Chicago notice.** This site provides applications using data that has been modified for use from its original source, www.cityofchicago.org, the official website of the City of Chicago. The City of Chicago makes no claims as to the content, accuracy, timeliness, or completeness of any of the data provided at this site. The data provided at this site is subject to change at any time. It is understood that the data provided at this site is being used at one's own risk.

## Reuse
The code is here to read and try. Please ask before reusing it in other work.
