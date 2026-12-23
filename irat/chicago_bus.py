import hashlib
import json
import re
import time
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from irat import config as C
from irat import sim_passes as P
from irat.geo import hex_cells, piece_positions

NO_NAME = "(no network or operator)"
OPERATOR_KEYS = ("network", "network:short", "operator", "operator:short")
SKIP_ROLES = ("platform", "stop")
SKIP_HIGHWAYS = ("platform", "bus_stop", "proposed", "construction")
ONE_WAY = ("yes", "true", "1", "-1", "reverse")
RETRY_HTTP = (406, 429, 500, 502, 503, 504)
DAYS = ("trips_weekday", "trips_sat", "trips_sun")


class OverpassError(RuntimeError):
    pass


def list_query(box, timeout_s=C.CHICAGO_BUS_TIMEOUT_S):
    south, west, north, east = (f"{v:.5f}" for v in box)
    return f'[out:json][timeout:{timeout_s}];relation["type"="route"]["route"="bus"]({south},{west},{north},{east});out tags;'


def detail_query(ids, timeout_s=C.CHICAGO_BUS_TIMEOUT_S):
    if not ids:
        raise ValueError("no relation ids")
    text = ",".join(str(int(i)) for i in ids)
    return f"[out:json][timeout:{timeout_s}];relation(id:{text})->.r;.r out body;way(r.r);out body geom;"


def ask(session, query, urls=C.CHICAGO_BUS_OVERPASS, timeout_s=C.CHICAGO_BUS_TIMEOUT_S, tries=6, sleep=time.sleep):
    wait, last = 15.0, ""
    for k in range(tries):
        url = urls[k % len(urls)]
        try:
            r = session.post(url, data={"data": query}, headers={"User-Agent": "road-quality-study/1.0", "Accept": "application/json"}, timeout=timeout_s + 30)
        except Exception as e:
            last = f"{type(e).__name__}"
        else:
            if r.status_code == 200:
                try:
                    d = r.json()
                except ValueError:
                    last = "the answer was not JSON"
                else:
                    if "elements" in d and "remark" not in d:
                        return d
                    last = str(d.get("remark", "the answer has no elements"))
            elif r.status_code in RETRY_HTTP:
                last = f"HTTP {r.status_code}"
            else:
                raise OverpassError(f"HTTP {r.status_code} from {url}: {r.text[:200]}")
        if k < tries - 1:
            print(f"    try {k + 1} of {tries} failed ({last}); waiting {wait:.0f} s")
            sleep(wait)
            wait = min(wait * 2, 240.0)
    raise OverpassError(f"gave up after {tries} tries: {last}")


def cached(session, query, folder, sleep=time.sleep, refresh=False, **kw):
    path = Path(folder) / f"{hashlib.sha256(query.encode()).hexdigest()[:20]}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8")), True
    d = ask(session, query, sleep=sleep, **kw)
    d["saved_on"] = date.today().isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(d), encoding="utf-8")
    tmp.replace(path)
    return d, False


def relations_of(data):
    out, seen = [], set()
    for e in data.get("elements", []):
        if e.get("type") == "relation" and e["id"] not in seen:
            seen.add(e["id"])
            out.append(e)
    return out


def ways_of(data):
    out = {}
    for e in data.get("elements", []):
        if e.get("type") != "way":
            continue
        pts = [(g["lon"], g["lat"]) for g in (e.get("geometry") or []) if g]
        out[e["id"]] = dict(points=pts, tags=e.get("tags") or {})
    return out


def operator_values(tags):
    out = []
    for key in OPERATOR_KEYS:
        out += [v.strip() for v in str(tags.get(key, "")).split(";") if v.strip()]
    return out


def is_ours(tags, names=C.CHICAGO_BUS_NAMES):
    for v in operator_values(tags):
        text = re.sub(r"[^a-z ]", " ", v.lower())
        for n in names:
            if re.search(rf"\b{re.escape(n)}\b", text):
                return True
    return False


def in_service(tags):
    return str(tags.get("state", "")).lower() not in ("proposed", "disused", "abandoned") and str(tags.get("disused", "")).lower() != "yes"


def operator_table(relations):
    names, refs = Counter(), {}
    for r in relations:
        tags = r.get("tags") or {}
        name = " | ".join(sorted(set(operator_values(tags)))) or NO_NAME
        names[name] += 1
        refs.setdefault(name, set()).add(route_ref(tags) or "")
    rows = [dict(network_or_operator=n, relations=c, distinct_refs=len(refs[n] - {""}), kept=is_ours({"network": n}) if n != NO_NAME else False,
                 examples=" ".join(sorted(refs[n] - {""})[:12])) for n, c in names.items()]
    return pd.DataFrame(rows, columns=["network_or_operator", "relations", "distinct_refs", "kept", "examples"]).sort_values(["relations", "network_or_operator"], ascending=[False, True]).reset_index(drop=True)


def route_ref(tags):
    ref = re.sub(r"\s+", "", str(tags.get("ref") or "")).upper()
    return ref or None


def ref_key(relation):
    tags = relation.get("tags") or {}
    return route_ref(tags) or f"NAME:{str(tags.get('name') or relation['id']).strip()}"


def way_list(relation, ways):
    both, single, missing, seen = [], [], 0, set()
    for m in relation.get("members") or []:
        role = str(m.get("role") or "").lower()
        if m.get("type") != "way" or role.startswith(SKIP_ROLES) or m["ref"] in seen:
            continue
        seen.add(m["ref"])
        w = ways.get(m["ref"])
        if w is None or len(w["points"]) < 2:
            missing += 1
            continue
        t = w["tags"]
        if str(t.get("highway", "")).lower() in SKIP_HIGHWAYS or "platform" in (t.get("public_transport"), t.get("railway")):
            continue
        one = role in ("forward", "backward") or str(t.get("oneway", "")).lower() in ONE_WAY or str(t.get("junction", "")).lower() == "roundabout"
        if str(t.get("oneway:bus", t.get("oneway:psv", ""))).lower() == "no":
            one = False
        (single if one else both).append(m["ref"])
    return both, single, missing


def route_shapes(relations, ways):
    groups, broken = {}, []
    for r in relations:
        both, single, missing = way_list(r, ways)
        if missing or not both + single:
            broken.append(dict(relation_id=r["id"], ref=ref_key(r), members_without_line=missing, ways_used=len(both) + len(single)))
        if both + single:
            groups.setdefault(ref_key(r), []).append((r, both, single))
    rows, dropped = [], []
    for key in sorted(groups):
        keep, seen = [], set()
        for r, both, single in sorted(groups[key], key=lambda g: g[0]["id"]):
            t = r.get("tags") or {}
            mark = (frozenset(both + single), str(t.get("from", "")).lower(), str(t.get("to", "")).lower())
            if mark in seen:
                dropped.append(r["id"])
                continue
            seen.add(mark)
            keep.append((r, both, single))
        if len(keep) == 1:
            r, both, single = keep[0]
            if both and single:
                parts = [(f"{key}|{r['id']}|all", both + single, 0.5), (f"{key}|{r['id']}|two_way", both, 0.5)]
            else:
                parts = [(f"{key}|{r['id']}|all", both + single, 1.0)]
        else:
            parts = [(f"{key}|{r['id']}|all", both + single, 1.0 / len(keep)) for r, both, single in keep]
        for shape_id, ids, weight in parts:
            rows.append(dict(shape_id=shape_id, ref=key, has_ref=not key.startswith("NAME:"), relation_id=int(shape_id.rsplit("|", 2)[1]), relations_of_ref=len(keep), weight=weight, way_ids=ids))
    cols = ["shape_id", "ref", "has_ref", "relation_id", "relations_of_ref", "weight", "way_ids"]
    return pd.DataFrame(rows, columns=cols), pd.DataFrame(broken, columns=["relation_id", "ref", "members_without_line", "ways_used"]), dropped


def assemble(way_ids, ways, to_utm):
    import shapely
    from shapely.ops import linemerge
    lines, seen = [], set()
    for i in way_ids:
        if i in seen:
            continue
        seen.add(i)
        pts = np.asarray(ways[i]["points"], float)
        xy = np.column_stack(to_utm.transform(pts[:, 0], pts[:, 1]))
        xy = xy[np.r_[True, np.any(np.diff(xy, axis=0) != 0, axis=1)]]
        if len(xy) >= 2:
            lines.append(shapely.LineString(xy))
    if not lines:
        return []
    if len(lines) == 1:
        return lines
    return list(shapely.get_parts(linemerge(lines)))


def clip_lines(lines, area):
    import shapely
    if not lines:
        return []
    parts = shapely.get_parts(shapely.intersection(np.array(lines, dtype=object), area))
    parts = parts[shapely.get_type_id(parts) == 1]
    return [g for g in parts if g.length > 0]


def groups_apart(lines, join_m=1.0):
    import shapely
    if not lines:
        return 0
    return int(shapely.get_num_geometries(shapely.union_all(shapely.buffer(np.array(lines, dtype=object), join_m))))


def shape_lines(shapes, ways, area, to_utm):
    import shapely
    rows, geoms, codes = [], [], []
    for code, s in enumerate(shapes.itertuples()):
        whole = assemble(s.way_ids, ways, to_utm)
        inside = clip_lines(whole, area)
        rows.append(dict(groups_apart=groups_apart(whole), km_total=sum(g.length for g in whole) / 1000.0, km_city=sum(g.length for g in inside) / 1000.0))
        geoms += inside
        codes += [code] * len(inside)
    info = pd.concat([shapes.drop(columns="way_ids").reset_index(drop=True), pd.DataFrame(rows, columns=["groups_apart", "km_total", "km_city"])], axis=1)
    if not geoms:
        return info, dict(x=np.zeros(0), y=np.zeros(0), line=np.zeros(0, int), geoms=geoms, codes=np.zeros(0, int))
    xy, line = shapely.get_coordinates(np.array(geoms, dtype=object), return_index=True)
    return info, dict(x=xy[:, 0], y=xy[:, 1], line=line, geoms=geoms, codes=np.array(codes, int))


def shape_cells(shape_ids, lines, res, to_ll, step_m=C.SIM_STEP_M):
    import shapely
    cols = ["shape_id", "cell", "length_m"]
    if not lines["geoms"]:
        return pd.DataFrame(columns=cols)
    g = np.array(lines["geoms"], dtype=object)
    idx, along, plen = piece_positions(shapely.length(g), step_m)
    x, y = shapely.get_coordinates(shapely.line_interpolate_point(g[idx], along)).T
    lon, lat = to_ll.transform(x, y)
    d = pd.DataFrame({"shape_id": np.asarray(shape_ids, dtype=object)[lines["codes"][idx]], "cell": hex_cells(lat, lon, res), "length_m": plen})
    return d.groupby(["shape_id", "cell"], as_index=False)["length_m"].sum()


def add_trips(info, slots=C.CHICAGO_BUS_SLOTS):
    total = info.groupby("ref")["weight"].sum()
    if len(total) and not np.allclose(total, 1.0):
        raise ValueError("route weights must add up to 1")
    return info.assign(**{d: info["weight"] * slots for d in DAYS})


def coverage_tables(info, lines, cells, pieces, to_utm, buffer_m=C.SIM_ROUTE_BUFFER_M, sd=C.SIM_GPS_SD_M, res=C.H3_RESOLUTION, epsg=C.UTM_CHICAGO):
    px, py, pk = P.resample_lines(lines["x"], lines["y"], lines["line"], P.SPACING_M)
    trips = info[list(DAYS)].to_numpy(float)
    ox, oy = to_utm.transform(pieces["lon"].to_numpy(), pieces["lat"].to_numpy())
    T = P.piece_trips(px, py, lines["codes"][pk], trips, ox, oy, buffer_m)
    ct = P.cell_passes(cells, info)
    on = np.flatnonzero(T.sum(axis=1) > 0)
    pc = pieces["cell"].to_numpy(dtype=object)
    stay, alt = P.jitter_stay(pieces["lat"].to_numpy()[on], pieces["lon"].to_numpy()[on], pc[on], sd, res, epsg)
    ids = pieces["piece_id"].to_numpy()
    return dict(points=np.column_stack([px, py]), piece_trips=pd.DataFrame({"piece_id": ids, "T_wd": T[:, 0].round(2), "T_sat": T[:, 1].round(2), "T_sun": T[:, 2].round(2)}),
                cover_cells=ct, jitter=pd.DataFrame({"piece_id": ids[on], "stay": stay.round(4), "alt_cell": alt}))


def load_coverage(pieces, folder=C.CHICAGO_BUS_DIR, res=C.H3_RESOLUTION, sd=C.SIM_GPS_SD_M):
    return P.load_coverage(res, sd, pieces.rename(columns={"cell": f"cell_res{res}"}), folder)


def capped_pieces(piece_trips, cov):
    T = piece_trips[["T_wd", "T_sat", "T_sun"]].to_numpy(float)
    N = cov["N"][:, cov["piece_cell"]].T.astype(float)
    on = T.sum(axis=1) > 0
    if not on.any():
        return dict(covered=0, capped_share=None, no_cell_share=None, passes_lost_share=None)
    over = on & (N > 0).any(axis=1) & (T > N + 0.5).any(axis=1)
    kept = np.minimum(T, N)
    return dict(covered=int(on.sum()), capped_share=float(over.sum() / on.sum()), no_cell_share=float((on & (N.sum(axis=1) <= 0)).sum() / on.sum()), passes_lost_share=float((T - kept).sum() / T.sum()))


def equipped_share(passes_per_route, slots=C.CHICAGO_BUS_SLOTS):
    if not 0 <= passes_per_route <= slots:
        raise ValueError("passes per route must lie between 0 and the number of slots")
    return passes_per_route / slots
