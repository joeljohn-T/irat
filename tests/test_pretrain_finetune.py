"""Phase 2: script 04b must use the same split and labels as scripts 03 and 04, keep India and
China_Drone out of pretraining, never use test folders, and resize without breaking the labels."""
import importlib.util
from pathlib import Path

import pytest

KAGGLE = Path(__file__).resolve().parents[1] / "scripts" / "kaggle"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, KAGGLE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


t4 = load("train04", "04_train_detectors.py")
b = load("pretrain04b", "04b_pretrain_finetune.py")

XML = ("<annotation><size><width>200</width><height>100</height></size>"
       "<object><name>D40</name><bndbox><xmin>20</xmin><ymin>10</ymin><xmax>60</xmax><ymax>30</ymax></bndbox></object>"
       "<object><name>D10</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>200</xmax><ymax>100</ymax></bndbox></object>"
       "<object><name>D44</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>9</xmax><ymax>9</ymax></bndbox></object>"
       "</annotation>")


def test_split_and_labels_same_as_script_04():
    stems = [f"India_{i:06d}" for i in range(7706)]
    assert b.make_split(stems) == t4.make_split(stems)
    assert b.split_hash(b.make_split(stems)) == t4.split_hash(t4.make_split(stems))
    assert b.to_yolo(XML) == t4.to_yolo(XML)
    assert b.CLASS_MAP == t4.CLASS_MAP and b.NAMES == t4.NAMES and b.SPLIT_ID == t4.SPLIT_ID
    assert b.EXPECTED_IMAGES == t4.EXPECTED_IMAGES and b.EXPECTED_BOXES == t4.EXPECTED_BOXES


def test_march_settings_unchanged_for_finetuning():
    march = {**t4.COMMON, **t4.MODELS["yolo11s"]}
    assert b.COMMON == march


def test_real_image_size_overrides_label_size():
    # label says 200 x 100, real image 400 x 200: same relative boxes
    assert b.to_yolo(XML, size=(400, 200)) == ["2 0.100000 0.100000 0.100000 0.100000",
                                               "0 0.250000 0.250000 0.500000 0.500000"]
    with pytest.raises(ValueError):
        b.to_yolo(XML, size=(0, 10))                     # no division by zero


def test_shrink_keeps_shape_and_never_enlarges():
    assert b.shrink_size(3650, 2044) == (640, 358)
    assert b.shrink_size(600, 600) == (600, 600)
    assert b.shrink_size(720, 720) == (640, 640)
    assert b.shrink_size(10000, 1) == (640, 1)           # never 0
    with pytest.raises(ValueError):
        b.shrink_size(0, 5)


def test_only_labelled_train_members_never_test():
    names = ["Japan/train/images/Japan_000001.jpg", "Japan/train/annotations/xmls/Japan_000001.xml",
             "Japan/train/images/Japan_000002.jpg",                     # no label: left out
             "Japan/train/annotations/xmls/Japan_000003.xml",           # no image: left out
             "Japan/test/images/Japan_009999.jpg", "Japan/test/train/images/x.jpg",
             "RDD2022/Norway/train/images/Norway_000001.JPG",
             "RDD2022/Norway/train/annotations/xmls/Norway_000001.xml"]
    p = b.pair_members(names)
    assert sorted(p) == ["Japan_000001", "Norway_000001"]
    assert not any("/test/" in m for pair in p.values() for m in pair)


def test_names_and_countries():
    assert b.out_stem("Czech", "Czech_000123") == "Czech_000123"
    assert b.out_stem("Czech", "000123") == "Czech_000123"
    assert not set(b.COUNTRIES) & {"India", "China_Drone"}
    assert len(b.COUNTRIES) == 5


def test_codes_and_time_estimate():
    assert b.all_codes(XML) == {"D40": 1, "D10": 1, "D44": 1}
    assert b.label_size(XML) == (200, 100)
    assert b.pretrain_hours(300, fraction=0.25, epochs=30) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        b.pretrain_hours(300, fraction=0)


# ---------------- figshare source (12 Dec 2026: the S3 country zips return HTTP 403) ----------------
def test_country_filter_reads_only_the_five_train_folders():
    names = ["RDD2022/Japan/train/images/Japan_000001.jpg",
             "RDD2022/Japan/train/annotations/xmls/Japan_000001.xml",
             "RDD2022/Japan/test/images/Japan_010600.jpg",
             "RDD2022/India/train/images/India_000001.jpg",
             "RDD2022/India/train/annotations/xmls/India_000001.xml",
             "RDD2022/China_Drone/train/images/China_Drone_000001.jpg",
             "RDD2022/China_MotorBike/train/images/China_MotorBike_000001.jpg",
             "RDD2022/China_MotorBike/test/images/China_MotorBike_001977.jpg",
             "Czech/train/images/Czech_000001.jpg",                       # no leading folder
             "RDD2022/Japan_extra/train/images/Japan_x.jpg"]              # not the Japan folder
    assert b.country_members(names, "Japan") == names[:2]
    assert b.country_members(names, "China_MotorBike") == [names[6]]
    assert b.country_members(names, "Czech") == [names[8]]
    picked = [n for c in b.COUNTRIES for n in b.country_members(names, c)]
    assert not any(x in n for n in picked for x in ("India", "China_Drone", "/test/"))
    for bad in ("India", "China_Drone"):
        with pytest.raises(ValueError):
            b.country_members(names, bad)


def test_figshare_source_constants():
    assert b.RDD_URL == "https://ndownloader.figshare.com/files/38030910"
    assert b.RDD_BYTES == 13_264_172_619 and len(b.RDD_MD5) == 32
    assert sorted(b.EXPECTED_TRAIN) == sorted(b.COUNTRIES)
    assert sum(b.EXPECTED_TRAIN.values()) == 28278


def test_md5_of(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"abc")
    assert b.md5_of(p, chunk=2) == "900150983cd24fb0d6963f7d28e17f72"


def _fake_rdd_zip(path):
    import cv2
    import numpy as np
    import zipfile
    def jpg(k):                                                    # every image different
        return cv2.imencode(".jpg", np.full((40, 80, 3), 10 + 10 * k, np.uint8))[1].tobytes()
    xml = XML.replace("<width>200</width><height>100</height>", "<width>80</width><height>40</height>")
    xml = xml.replace("<xmax>200</xmax><ymax>100</ymax>", "<xmax>80</xmax><ymax>40</ymax>")
    with zipfile.ZipFile(path, "w") as z:
        for j, c in enumerate(["Japan", "Czech", "Norway", "United_States", "China_MotorBike", "India", "China_Drone"]):
            for i in range(2):
                z.writestr(f"RDD2022/{c}/train/images/{c}_{i:06d}.jpg", jpg(2 * j + i))
                z.writestr(f"RDD2022/{c}/train/annotations/xmls/{c}_{i:06d}.xml", xml)
            if c != "China_Drone":
                z.writestr(f"RDD2022/{c}/test/images/{c}_{9:06d}.jpg", jpg(20))


def test_prepare_end_to_end_on_a_fake_zip(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    import json
    import zipfile
    (tmp_path / "input" / "rdd").mkdir(parents=True)
    _fake_rdd_zip(tmp_path / "input" / "rdd" / b.RDD_ZIP)
    for k, v in dict(INPUT=tmp_path / "input", TMP=tmp_path / "tmp", WORK=tmp_path / "work",
                     TESTING=True, problems=[]).items():
        monkeypatch.setattr(b, k, v)
    (tmp_path / "work").mkdir()
    manifest, out = b.prepare()
    assert b.problems == []
    with zipfile.ZipFile(out) as z:
        imgs = [n for n in z.namelist() if n.startswith("images/train/")]
        m = json.loads(z.read("manifest.json"))
    assert len(imgs) == 10                                           # 5 countries x 2 train images
    assert not any(x in n for n in imgs for x in ("India", "China_Drone", "000009"))
    assert sorted(m["countries"]) == sorted(b.COUNTRIES)
    assert all(v["images"] == 2 and v["test_files_skipped"] == 1 for v in m["countries"].values())
    assert (tmp_path / "input" / "rdd" / b.RDD_ZIP).exists()         # an input copy is never deleted


def _serve(handler):
    import http.server
    import threading
    srv = http.server.HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}/f"


def test_download_resumes_after_a_broken_connection(tmp_path, monkeypatch):
    import http.server
    data = bytes(range(256)) * 400
    calls = []

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            rng = self.headers.get("Range")
            calls.append(rng)
            if rng is None:                                   # first try: connection breaks half-way
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data[:len(data) // 2])
                self.wfile.flush()
                self.connection.close()
                return
            start = int(rng.split("=")[1].rstrip("-"))
            self.send_response(206)
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            self.wfile.write(data[start:])

    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    srv, url = _serve(H)
    try:
        p = tmp_path / "f.zip"
        assert b.download(url, p, size=len(data)) == len(data)
        assert p.read_bytes() == data
        assert calls[0] is None and calls[1] == f"bytes={len(data) // 2}-"
    finally:
        srv.shutdown()


def test_download_stops_at_once_on_403(tmp_path, monkeypatch):
    import http.server
    calls = []

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            calls.append(1)
            self.send_response(403)
            self.end_headers()

    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    srv, url = _serve(H)
    try:
        with pytest.raises(RuntimeError, match="HTTP 403"):
            b.download(url, tmp_path / "f.zip", size=10)
        assert len(calls) == 1
    finally:
        srv.shutdown()


def test_prepare_reads_an_extracted_copy_the_same_way(tmp_path, monkeypatch):
    """Kaggle unzips an uploaded zip: the extracted folder must give the same result as the zip."""
    pytest.importorskip("cv2")
    import json
    import zipfile
    zip_path = tmp_path / "fake.zip"
    _fake_rdd_zip(zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp_path / "input" / "rdd2022-figshare")
    for k, v in dict(INPUT=tmp_path / "input", TMP=tmp_path / "tmp", WORK=tmp_path / "work",
                     TESTING=True, problems=[]).items():
        monkeypatch.setattr(b, k, v)
    (tmp_path / "work").mkdir()
    assert b.rdd_folder() == tmp_path / "input" / "rdd2022-figshare" / "RDD2022"
    manifest, out = b.prepare()
    assert b.problems == []
    with zipfile.ZipFile(out) as z:
        imgs = [n for n in z.namelist() if n.startswith("images/train/")]
        m = json.loads(z.read("manifest.json"))
    assert len(imgs) == 10
    assert not any(x in n for n in imgs for x in ("India", "China_Drone", "000009"))
    assert all(v["images"] == 2 and v["test_files_skipped"] == 1 for v in m["countries"].values())
    assert "extracted copy" in m["source"]


def test_no_folder_when_a_country_is_missing(tmp_path, monkeypatch):
    for c in ["Japan", "Czech", "Norway", "United_States"]:                   # China_MotorBike missing
        (tmp_path / "RDD2022" / c / "train" / "annotations" / "xmls").mkdir(parents=True)
    monkeypatch.setattr(b, "INPUT", tmp_path)
    assert b.rdd_folder() is None
    (tmp_path / "RDD2022" / "China_MotorBike" / "train" / "annotations" / "xmls").mkdir(parents=True)
    assert b.rdd_folder() == tmp_path / "RDD2022"
    (tmp_path / "RDD2022" / "a.txt").write_text("x")
    assert "a.txt" in b.list_files(tmp_path / "RDD2022")


def test_inputs_behind_a_symbolic_link_are_found(tmp_path, monkeypatch):
    """Kaggle mounts each input as a link; from Python 3.13 a plain "**" glob does not enter it."""
    real = tmp_path / "real" / "RDD2022_released_through_CRDDC2022" / "RDD2022"
    for c in b.COUNTRIES:
        (real / c / "train" / "annotations" / "xmls").mkdir(parents=True)
    (tmp_path / "real" / b.PACKED).write_text("x")
    (tmp_path / "input").mkdir()
    try:
        (tmp_path / "input" / "rdd2022-figshare-zip").symlink_to(tmp_path / "real", target_is_directory=True)
    except OSError:
        pytest.skip("this system cannot make symbolic links")
    monkeypatch.setattr(b, "INPUT", tmp_path / "input")
    assert b.rdd_folder() == tmp_path / "input" / "rdd2022-figshare-zip" / "RDD2022_released_through_CRDDC2022" / "RDD2022"
    assert len(b.input_glob(f"**/{b.PACKED}")) == 1


def test_input_search_finds_deep_files_and_folders(tmp_path, monkeypatch):
    """Kaggle layout from the 12 Dec log: /kaggle/input/datasets/<user>/<name>/..."""
    deep = tmp_path / "datasets" / "joeljohn77" / "rdd2022-figshare-zip" / "RDD2022_released_through_CRDDC2022" / "RDD2022"
    for c in b.COUNTRIES + ["India"]:
        (deep / c / "train" / "annotations" / "xmls").mkdir(parents=True)
    (tmp_path / "datasets" / "x" / "y").mkdir(parents=True)
    (tmp_path / "datasets" / "x" / "y" / b.PACKED).write_text("z")
    (tmp_path / "datasets" / "x" / "y" / ("not_" + b.PACKED)).write_text("z")
    monkeypatch.setattr(b, "INPUT", tmp_path)
    assert b.rdd_folder() == deep
    assert b.input_glob(f"**/{b.PACKED}") == [tmp_path / "datasets" / "x" / "y" / b.PACKED]
    assert b.input_glob("**/India/train/annotations/xmls") == [deep / "India" / "train" / "annotations" / "xmls"]
    assert b.input_glob("**/Japan_extra/train") == []
    with pytest.raises(ValueError):
        b.input_glob("India/train")
    b.show_input()                                                      # must not fail


def test_prepare_reads_the_doubled_country_folders(tmp_path, monkeypatch):
    """Kaggle layout from the 12 Dec console check: RDD2022/<country>/<country>/train/... The counts
    must be the same as for the plain layout, and India and China_Drone must stay out."""
    pytest.importorskip("cv2")
    import json
    import zipfile
    zip_path = tmp_path / "fake.zip"
    _fake_rdd_zip(zip_path)
    root = tmp_path / "input" / "datasets" / "joeljohn77" / "rdd2022-figshare-zip" / "RDD2022_released_through_CRDDC2022" / "RDD2022"
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():
            c, rest = n.split("/", 2)[1], n.split("/", 2)[2]          # RDD2022/<c>/<rest>
            out = root / c / c / rest
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(n))
    for k, v in dict(INPUT=tmp_path / "input", TMP=tmp_path / "tmp", WORK=tmp_path / "work",
                     TESTING=True, problems=[]).items():
        monkeypatch.setattr(b, k, v)
    (tmp_path / "work").mkdir()
    assert b.rdd_folder() == root
    assert b.country_train(root, "Japan") == root / "Japan" / "Japan" / "train"
    manifest, out = b.prepare()
    assert b.problems == []
    with zipfile.ZipFile(out) as z:
        imgs = [n for n in z.namelist() if n.startswith("images/train/")]
        m = json.loads(z.read("manifest.json"))
    assert len(imgs) == 10                                           # 5 countries x 2 train images
    assert not any(x in n for n in imgs for x in ("India", "China_Drone", "000009"))
    assert all(v["images"] == 2 and v["test_files_skipped"] == 1 for v in m["countries"].values())


def test_doubled_layout_still_needs_all_five_countries(tmp_path, monkeypatch):
    root = tmp_path / "RDD2022"
    for c in ["Japan", "Czech", "Norway", "United_States"]:                   # China_MotorBike missing
        (root / c / c / "train" / "annotations" / "xmls").mkdir(parents=True)
    (root / "China_Drone" / "China_Drone" / "train" / "annotations" / "xmls").mkdir(parents=True)
    monkeypatch.setattr(b, "INPUT", tmp_path)
    assert b.rdd_folder() is None                                    # China_Drone is no stand-in
    assert b.country_train(root, "China_MotorBike") is None
    (root / "China_MotorBike" / "China_MotorBike" / "train" / "annotations" / "xmls").mkdir(parents=True)
    assert b.rdd_folder() == root


def test_list_files_enters_linked_folders(tmp_path):
    (tmp_path / "real" / "Japan" / "train").mkdir(parents=True)
    (tmp_path / "real" / "Japan" / "train" / "a.xml").write_text("x")
    (tmp_path / "top").mkdir()
    try:
        (tmp_path / "top" / "Japan").symlink_to(tmp_path / "real" / "Japan", target_is_directory=True)
    except OSError:
        pytest.skip("this system cannot make symbolic links")
    assert b.list_files(tmp_path / "top") == ["Japan/train/a.xml"]


def test_listing_shows_real_counts_at_the_depth_limit(tmp_path, monkeypatch, capsys):
    """The 12 Dec log showed "RDD2022/ [0 folders, 0 files]" at the last level although it held 7 folders."""
    deep = tmp_path / "a" / "b" / "RDD2022"
    for c in ["Japan", "Czech"]:
        (deep / c / "x").mkdir(parents=True)
    monkeypatch.setattr(b, "INPUT", tmp_path)
    b.show_input(depth=3)
    out = capsys.readouterr().out
    assert "a/b/RDD2022/  [2 folders, 0 files] (not listed deeper)" in out
    assert "Japan" not in out
