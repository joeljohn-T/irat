# ---------------------------------------------------------------------------
# IRAT major project | Tier 1 (Detect) | Phase 3, severity grades
# 09a_card_cameras.py
#
# What it does: downloads only the calibration (trajectory) file of each CARD
#   sequence that has a box in results/phase3_07_card_check/boxes.csv and saves
#   the left-camera intrinsics (fx, fy, cx, cy, distortion, image size) to
#   card_cameras.csv. Script 09 needs them to turn a box width in pixels into
#   millimetres. No LiDAR or pictures are downloaded.
#
# How to run: Kaggle notebook, CPU, Internet on, no inputs, secret HF_TOKEN set
#   (the same token as script 07). Paste this file into one cell and run it.
#   About 1 minute (28 small JSON files).
#
# Expected output: /kaggle/working/card_cameras.csv with 28 rows and the line
#   "RESULT: ALL CHECKS PASSED". Download it and save it on the laptop as
#   D:\irat-major\results\phase3_07_card_check\card_cameras.csv
# Paste back: the block from SUMMARY to the end.
# Licence: CARD Germany is CC BY 4.0.
# ---------------------------------------------------------------------------
import json
import os
import time

REPOS = {
    "CARD-Data/CARD-Germany-Batch1": "germany_2days",
    "CARD-Data/CARD-Germany-Batch2": "germany_batch2",
    "CARD-Data/CARD-Germany-Batch3": "germany_batch3",
}
# The sequences that have boxes in script 07's boxes.csv (15 Dec 2026)
SEQUENCES = [
    "germany_5_sw", "germany_day2_4", "germany_night_1", "germany_8", "germany_day2_7",
    "germany_6", "bibi_night_4", "Munich4_S7s", "germany_day2_10", "germany_day2_11",
    "germany_13", "germany_day2_1", "germany_day2_3", "bibi_night_3", "germany_night_2",
    "germany_day2_5", "germany_night_3", "germany_10", "germany_7_slope", "germany_day2_15",
    "germany_day2_2", "Munich11_slam", "germany_4", "germany_day2_6", "Ingol2",
    "Ingol_slam2", "Munich2_slam", "augsburg_bumps_slam2",
]
OUT = "/kaggle/working"
TMP = "/kaggle/temp/card_cameras"


def get_token():
    token = os.environ.get("HF_TOKEN")
    if not token:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
    assert token, "no HF_TOKEN"
    return token


def fetch(repo, path, token, tries=6):
    from huggingface_hub import hf_hub_download
    for attempt in range(tries):
        try:
            return hf_hub_download(repo, path, repo_type="dataset", token=token,
                                   local_dir=os.path.join(TMP, repo.split("/")[-1]))
        except Exception as err:          # rate limit or dropped connection
            if attempt == tries - 1 or "EntryNotFound" in type(err).__name__ or "403" in str(err) or "401" in str(err):
                raise
            time.sleep(20 * (attempt + 1))


def camera_row(seq, repo, path, cam):
    dist = list(cam.get("dist_coeffs", [0, 0, 0, 0, 0]))[:5] + [0.0] * 5
    return {"sequence": seq, "repo": repo, "path": path,
            "image_width": cam["image_width"], "image_height": cam["image_height"],
            "fx": cam["fx"], "fy": cam["fy"], "cx": cam["cx"], "cy": cam["cy"],
            "k1": dist[0], "k2": dist[1], "p1": dist[2], "p2": dist[3], "k3": dist[4]}


def main():
    import pandas as pd
    from huggingface_hub import HfApi
    os.makedirs(OUT, exist_ok=True)
    token = get_token()
    api = HfApi(token=token)
    where = {}
    for repo, root in REPOS.items():
        for item in api.list_repo_tree(repo, path_in_repo=root, repo_type="dataset"):
            name = item.path.split("/")[-1]
            if not hasattr(item, "size") and name in SEQUENCES:
                where.setdefault(name, []).append((repo, item.path))
    problems = []

    def check(ok, text):
        print(("ok      " if ok else "PROBLEM ") + text)
        if not ok:
            problems.append(text)

    rows = []
    for seq in SEQUENCES:
        places = where.get(seq, [])
        if len(places) != 1:
            check(False, f"{seq}: found in {len(places)} places (need exactly 1)")
            continue
        repo, path = places[0]
        local = fetch(repo, f"{path}/export/output.laz.trajectory.json", token)
        with open(local) as fh:
            cam = json.load(fh)["camera_infos"]["cam_1"]
        os.remove(local)
        rows.append(camera_row(seq, repo, path, cam))
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT, "card_cameras.csv"), index=False)

    check(len(table) == len(SEQUENCES), f"{len(SEQUENCES)} sequences have a camera ({len(table)})")
    if len(table):
        check(bool(table.fx.between(300, 6000).all() and table.fy.between(300, 6000).all()),
              "fx and fy between 300 and 6000 px")
        check(bool((abs(table.cx - table.image_width / 2) < 0.2 * table.image_width).all()),
              "cx near the middle of the picture")
    print("\nSUMMARY")
    if len(table):
        print(table[["sequence", "image_width", "image_height", "fx", "fy", "cx", "cy", "k1"]].to_string(index=False))
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("RESULT: " + ("ALL CHECKS PASSED" if not problems else "look at the PROBLEM lines"))


if __name__ == "__main__":
    main()
