import hashlib
import json
import time
from datetime import date
from pathlib import Path

from irat import chicago_bus as B
from irat import config as C

AGENT = {"User-Agent": "road-quality-study/1.0", "Accept-Encoding": "identity"}
MEMBER = {"n": "node", "w": "way", "r": "relation"}
BLOCK = 1 << 20


class MapFileError(RuntimeError):
    pass


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(BLOCK), b""):
            h.update(block)
    return h.hexdigest()


def dated_source(session, url):
    with session.get(url, headers={**AGENT, "Range": "bytes=0-3"}, stream=True, timeout=60, allow_redirects=True) as r:
        if r.status_code not in (200, 206) or "text/html" in r.headers.get("Content-Type", "").lower():
            raise MapFileError(f"the map server answered HTTP {r.status_code}; run the same command again later")
        real = r.url
    m = session.get(real + ".md5", headers=AGENT, timeout=60)
    words = m.text.split() if m.status_code == 200 else []
    if not words or len(words[0]) != 32:
        raise MapFileError("the map server gave no checksum; run the same command again later")
    return dict(url=real, md5=words[0].lower())


def download(session, url, folder, refresh=False, tries=8, sleep=time.sleep):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    target, part, note = folder / "map.osm.pbf", folder / "map.part", folder / "map.json"
    if refresh:
        for p in (target, part, note):
            p.unlink(missing_ok=True)
    source = json.loads(note.read_text(encoding="utf-8")) if note.exists() else None
    if target.exists() and source:
        if md5_of(target) == source["md5"]:
            return target, source, True
        target.unlink()
    if source is None:
        source = dict(dated_source(session, url), saved_on=date.today().isoformat())
        note.write_text(json.dumps(source, indent=2), encoding="utf-8")
        part.unlink(missing_ok=True)
    for turn in range(tries):
        have = part.stat().st_size if part.exists() else 0
        try:
            with session.get(source["url"], headers={**AGENT, "Range": f"bytes={have}-"}, stream=True, timeout=120) as r:
                if r.status_code == 404:
                    note.unlink(missing_ok=True)
                    part.unlink(missing_ok=True)
                    raise MapFileError("this day's map file is gone from the server; run the same command again for a newer one")
                if r.status_code == 416:
                    whole = have
                elif r.status_code in (200, 206):
                    if r.status_code == 200:
                        have = 0
                    whole = have + int(r.headers.get("Content-Length", 0))
                    shown = have
                    with open(part, "ab" if have else "wb") as f:
                        for block in r.iter_content(BLOCK):
                            f.write(block)
                            have += len(block)
                            if have - shown >= 50e6:
                                shown = have
                                print(f"    {have / 1e6:,.0f} of {whole / 1e6:,.0f} MB", flush=True)
                else:
                    raise OSError(f"HTTP {r.status_code}")
            if have < whole:
                raise OSError("the connection broke")
            break
        except OSError as e:
            print(f"    stopped at {(part.stat().st_size if part.exists() else 0) / 1e6:,.0f} MB ({str(e)[:80]}); going on from there")
            sleep(min(60.0, 5.0 * 2 ** turn))
    else:
        raise MapFileError("the map file did not arrive; run the same command again, it goes on from where it stopped")
    if md5_of(part) != source["md5"]:
        part.unlink()
        note.unlink(missing_ok=True)
        raise MapFileError("the map file arrived damaged and was removed; run the same command again")
    part.replace(target)
    return target, source, False


def bus_relations(path):
    import osmium
    out = []
    for r in osmium.FileProcessor(str(path), osmium.osm.RELATION).with_filter(osmium.filter.TagFilter(("route", "bus"))):
        tags = {t.k: t.v for t in r.tags}
        if tags.get("type") == "route":
            out.append(dict(type="relation", id=r.id, tags=tags, members=[dict(type=MEMBER.get(m.type, m.type), ref=m.ref, role=m.role) for m in r.members]))
    return out


def way_lines(path, ids):
    import osmium
    ids = {int(i) for i in ids}
    if not ids:
        return {}
    tags, refs = {}, {}
    for w in osmium.FileProcessor(str(path), osmium.osm.WAY).with_filter(osmium.filter.IdFilter(ids)):
        tags[w.id] = {t.k: t.v for t in w.tags}
        refs[w.id] = [n.ref for n in w.nodes]
    need = {n for r in refs.values() for n in r}
    place = {}
    if need:
        for n in osmium.FileProcessor(str(path), osmium.osm.NODE).with_filter(osmium.filter.IdFilter(need)):
            if n.location.valid():
                place[n.id] = (n.location.lon, n.location.lat)
    return {i: dict(points=[place[n] for n in refs[i] if n in place], tags=tags[i]) for i in refs}


def map_time(path):
    import osmium
    with osmium.io.Reader(str(path), osmium.osm.NOTHING) as r:
        return r.header().get("osmosis_replication_timestamp") or "unknown date"


def routes(path):
    listed = bus_relations(path)
    kept = [r for r in listed if B.is_ours(r["tags"]) and B.in_service(r["tags"])]
    return listed, kept, way_lines(path, {m["ref"] for r in kept for m in r["members"] if m["type"] == "way"})
