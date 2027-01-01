"""
25_fetch_odbl_boundaries.py
---------------------------
Fetches open-licensed (ODbL 1.0 / CC BY 4.0) sub-district boundaries, major rivers,
and terrain elevation metadata for Kerala's zoomed district UI:
1. 77 Kerala Taluks (admin_level=6) from OpenStreetMap Overpass API (ODbL 1.0).
2. Kerala Grama Panchayats / Municipalities / Corporations from OpenDataKerala
   lsg-kerala-data (ODbL 1.0, derived from OSM).
3. Major Kerala river channels (Periyar, Pamba, Chalakudy, Manimala, Achankovil,
   Muvattupuzha, Meenachil, Bharathapuzha, Chaliyar, Kabini, etc.) from OSM Overpass (ODbL 1.0).
4. Mean surface elevation per Taluk/LSGD centroid via Open-Meteo Elevation API
   (Copernicus DEM 90m, CC BY 4.0) as an honest physical lowland exposure indicator.
5. Writes Data/boundaries/ATTRIBUTION_ODbL.md preserving exact upstream licenses.
"""

from __future__ import annotations

import json
import math
import os
import time
import numpy as np
import requests

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "Data")
BOUND_DIR = os.path.join(DATA, "boundaries")
os.makedirs(BOUND_DIR, exist_ok=True)

HDR = {"User-Agent": "KeralaFloodEarlyWarning/1.0 (Academic Research; ODbL attribution)"}
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
ODK_LSG_URL = "https://raw.githubusercontent.com/opendatakerala/lsg-kerala-data/main/data/kerala_lsg_data.geojson"
OM_ELEV_URL = "https://api.open-meteo.com/v1/elevation"


def norm_dist(s: str) -> str:
    s = str(s or "").strip().title()
    alias = {
        "Palghat": "Palakkad", "Trichur": "Thrissur", "Pattanamtitta": "Pathanamthitta",
        "Kasargod": "Kasaragod", "Allepey": "Alappuzha", "Trivandrum": "Thiruvananthapuram",
        "Quilon": "Kollam", "Calicut": "Kozhikode", "Cannanore": "Kannur", "Cochin": "Ernakulam",
        "Thiruvanathapuram": "Thiruvananthapuram",
    }
    return alias.get(s, s)


def point_in_ring(x: float, y: float, ring: list[list[float]]) -> bool:
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def point_in_geom(lon: float, lat: float, geom: dict) -> bool:
    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    if gtype == "Polygon":
        return point_in_ring(lon, lat, coords[0])
    if gtype == "MultiPolygon":
        return any(point_in_ring(lon, lat, poly[0]) for poly in coords if poly)
    return False


def geom_centroid(geom: dict) -> tuple[float, float]:
    pts = []
    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    if gtype == "Polygon" and coords:
        pts = coords[0]
    elif gtype == "MultiPolygon" and coords:
        pts = max((p[0] for p in coords if p), key=len)
    if not pts:
        return 76.3, 10.2
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return float(np.mean(xs)), float(np.mean(ys))


def rdp_simplify(pts: list[list[float]], eps: float) -> list[list[float]]:
    if len(pts) <= 4:
        return [[round(p[0], 4), round(p[1], 4)] for p in pts]
    # Iterative Douglas-Peucker avoiding deep recursion
    keep = np.zeros(len(pts), dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a <= 1:
            continue
        ax, ay = pts[a][0], pts[a][1]
        bx, by = pts[b][0], pts[b][1]
        dx, dy = bx - ax, by - ay
        seg_len2 = dx * dx + dy * dy
        max_d2 = -1.0
        max_idx = -1
        for k in range(a + 1, b):
            px, py = pts[k][0], pts[k][1]
            if seg_len2 <= 1e-18:
                d2 = (px - ax) ** 2 + (py - ay) ** 2
            else:
                t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len2))
                qx, qy = ax + t * dx, ay + t * dy
                d2 = (px - qx) ** 2 + (py - qy) ** 2
            if d2 > max_d2:
                max_d2 = d2
                max_idx = k
        if max_d2 > eps * eps and max_idx != -1:
            keep[max_idx] = True
            stack.append((a, max_idx))
            stack.append((max_idx, b))
    out = [[round(pts[i][0], 4), round(pts[i][1], 4)] for i in range(len(pts)) if keep[i]]
    if len(out) >= 3 and out[0] != out[-1]:
        out.append(out[0])
    return out if len(out) >= 4 else [[round(p[0], 4), round(p[1], 4)] for p in pts[:4]]


def simplify_geom(geom: dict, eps: float = 0.0012) -> dict:
    gt = geom.get("type")
    coords = geom.get("coordinates", [])
    if gt == "Polygon":
        return {"type": "Polygon", "coordinates": [rdp_simplify(coords[0], eps)]}
    if gt == "MultiPolygon":
        polys = [[rdp_simplify(p[0], eps)] for p in coords if p and len(p[0]) >= 3]
        return {"type": "MultiPolygon", "coordinates": polys}
    if gt == "LineString":
        # Non-closed polyline
        return {"type": "LineString", "coordinates": [[round(p[0], 4), round(p[1], 4)] for i, p in enumerate(coords) if i == 0 or i == len(coords) - 1 or i % 3 == 0]}
    return geom


def batch_elevations(lons: list[float], lats: list[float]) -> list[float | None]:
    elevs: list[float | None] = [None] * len(lons)
    for start in range(0, len(lons), 80):
        end = min(len(lons), start + 80)
        try:
            r = requests.get(
                OM_ELEV_URL,
                params={
                    "latitude": ",".join(f"{v:.4f}" for v in lats[start:end]),
                    "longitude": ",".join(f"{v:.4f}" for v in lons[start:end]),
                },
                headers=HDR,
                timeout=20,
            )
            if r.status_code == 200:
                vals = r.json().get("elevation", [])
                for i, v in enumerate(vals):
                    elevs[start + i] = float(v) if v is not None else None
        except Exception:
            pass
        time.sleep(0.15)
    return elevs


def _stitch_osm_rings(ways_pts: list[list[list[float]]]) -> list[list[list[float]]]:
    """Assemble OSM outer ways into closed GeoJSON linear rings."""
    segs = [list(w) for w in ways_pts if len(w) >= 2]
    rings = []
    while segs:
        cur = segs.pop(0)
        changed = True
        while changed and (cur[0] != cur[-1]) and segs:
            changed = False
            for idx, w in enumerate(segs):
                if cur[-1] == w[0]:
                    cur.extend(w[1:])
                    segs.pop(idx)
                    changed = True
                    break
                if cur[-1] == w[-1]:
                    cur.extend(list(reversed(w[:-1])))
                    segs.pop(idx)
                    changed = True
                    break
                if cur[0] == w[-1]:
                    cur = w[:-1] + cur
                    segs.pop(idx)
                    changed = True
                    break
                if cur[0] == w[0]:
                    cur = list(reversed(w[1:])) + cur
                    segs.pop(idx)
                    changed = True
                    break
        if len(cur) >= 4:
            if cur[0] != cur[-1]:
                cur.append(cur[0])
            rings.append(cur)
    return rings


def fetch_osm_taluks(dist_feats: list[dict]) -> dict:
    print("Fetching 77 Kerala Taluks (admin_level=6) from OSM Overpass (ODbL 1.0)...", flush=True)
    q = """
    [out:json][timeout:60];
    area["name"="Kerala"]["boundary"="administrative"]->.kl;
    relation(area.kl)["boundary"="administrative"]["admin_level"="6"];
    out geom;
    """
    r = requests.get(OVERPASS_URL, params={"data": q}, headers=HDR, timeout=75)
    r.raise_for_status()
    els = r.json().get("elements", [])
    feats = []
    lons, lats = [], []
    for el in els:
        tags = el.get("tags", {})
        name = tags.get("name:en") or tags.get("name") or f"Taluk_{el.get('id')}"
        outer_ways = []
        for mem in el.get("members", []):
            if mem.get("type") == "way" and mem.get("role", "outer") in ("outer", "") and "geometry" in mem:
                outer_ways.append([[p["lon"], p["lat"]] for p in mem["geometry"]])
        rings = _stitch_osm_rings(outer_ways)
        if not rings:
            continue
        geom = {"type": "MultiPolygon", "coordinates": [[r] for r in rings]} if len(rings) > 1 else {"type": "Polygon", "coordinates": [rings[0]]}
        sgeom = simplify_geom(geom, eps=0.0012)
        clon, clat = geom_centroid(sgeom)
        parent_dist = None
        for df in dist_feats:
            if point_in_geom(clon, clat, df["geometry"]):
                parent_dist = df["properties"]["district"]
                break
        if not parent_dist:
            continue
        lons.append(clon)
        lats.append(clat)
        feats.append({
            "type": "Feature",
            "properties": {"taluk": str(name).strip(), "district": parent_dist, "source": "OpenStreetMap (ODbL 1.0)"},
            "geometry": sgeom,
        })
    elevs = batch_elevations(lons, lats)
    for ft, ev in zip(feats, elevs):
        ft["properties"]["elev_m"] = round(ev, 1) if ev is not None else None
        ft["properties"]["lowland_flag"] = bool(ev is not None and ev <= 15.0)
    print(f"  Saved {len(feats)} Kerala Taluks across {len({f['properties']['district'] for f in feats})} districts.", flush=True)
    return {"type": "FeatureCollection", "features": feats}


def fetch_odk_lsgd(dist_feats: list[dict]) -> dict:
    print("Fetching Kerala LSGD Panchayats/Municipalities from OpenDataKerala (ODbL 1.0)...", flush=True)
    r = requests.get(ODK_LSG_URL, headers=HDR, timeout=60)
    r.raise_for_status()
    raw = r.json()
    feats = []
    lons, lats = [], []
    for ft in raw.get("features", []):
        props = ft.get("properties", {})
        geom = ft.get("geometry")
        if not geom:
            continue
        sgeom = simplify_geom(geom, eps=0.0012)
        clon, clat = geom_centroid(sgeom)
        d_raw = props.get("District") or props.get("district") or props.get("DIST_NAME") or ""
        d_norm = norm_dist(d_raw) if d_raw else None
        if not d_norm or d_norm not in {df["properties"]["district"] for df in dist_feats}:
            for df in dist_feats:
                if point_in_geom(clon, clat, df["geometry"]):
                    d_norm = df["properties"]["district"]
                    break
        name = props.get("LSGD") or props.get("name") or props.get("LSGI_NAME") or props.get("NAME") or "Local Body"
        ltype = props.get("Lsgd_Type") or props.get("TYPE") or props.get("type") or "LSGD"
        lons.append(clon)
        lats.append(clat)
        feats.append({
            "type": "Feature",
            "properties": {
                "lsgd": str(name).strip(),
                "lsgd_type": str(ltype).strip(),
                "district": d_norm or "Unknown",
                "source": "OpenDataKerala / OSM (ODbL 1.0)",
            },
            "geometry": sgeom,
        })
    elevs = batch_elevations(lons, lats)
    for ft, ev in zip(feats, elevs):
        ft["properties"]["elev_m"] = round(ev, 1) if ev is not None else None
        ft["properties"]["lowland_flag"] = bool(ev is not None and ev <= 15.0)
    print(f"  Saved {len(feats)} Kerala LSGD polygons.", flush=True)
    return {"type": "FeatureCollection", "features": feats}


def fetch_osm_rivers() -> dict:
    print("Fetching major Kerala rivers from OSM Overpass (ODbL 1.0)...", flush=True)
    q = """
    [out:json][timeout:60];
    area["name"="Kerala"]["boundary"="administrative"]->.kl;
    way(area.kl)["waterway"="river"]["name"~"Periyar|Pamba|Chalakudy|Manimala|Achankovil|Muvattupuzha|Meenachil|Bharathapuzha|Chaliyar|Kabini|Kallada|Vamanapuram|Valapattanam|Chandragiri|Karamana",i];
    out geom;
    """
    r = requests.get(OVERPASS_URL, params={"data": q}, headers=HDR, timeout=75)
    r.raise_for_status()
    els = r.json().get("elements", [])
    feats = []
    for el in els:
        geom_pts = el.get("geometry", [])
        if len(geom_pts) < 2:
            continue
        coords = [[round(p["lon"], 4), round(p["lat"], 4)] for i, p in enumerate(geom_pts) if i == 0 or i == len(geom_pts) - 1 or i % 2 == 0]
        if len(coords) < 2:
            continue
        rname = el.get("tags", {}).get("name") or "River"
        feats.append({
            "type": "Feature",
            "properties": {"river": rname, "source": "OpenStreetMap (ODbL 1.0)"},
            "geometry": {"type": "LineString", "coordinates": coords},
        })
    print(f"  Saved {len(feats)} Kerala river channel segments.", flush=True)
    return {"type": "FeatureCollection", "features": feats}


def main():
    with open(os.path.join(DATA, "kerala_districts_wgs84.geojson"), encoding="utf-8") as f:
        kl_gj = json.load(f)
    dist_feats = kl_gj["features"]

    taluks = fetch_osm_taluks(dist_feats)
    with open(os.path.join(BOUND_DIR, "kerala_taluks_odbl.geojson"), "w", encoding="utf-8") as f:
        json.dump(taluks, f, separators=(",", ":"))

    lsgds = fetch_odk_lsgd(dist_feats)
    with open(os.path.join(BOUND_DIR, "kerala_lsgd_odbl.geojson"), "w", encoding="utf-8") as f:
        json.dump(lsgds, f, separators=(",", ":"))

    rivers = fetch_osm_rivers()
    with open(os.path.join(BOUND_DIR, "kerala_rivers_odbl.geojson"), "w", encoding="utf-8") as f:
        json.dump(rivers, f, separators=(",", ":"))

    attr = """# Sub-District Boundaries, Rivers & Elevation Attribution

- **Kerala Taluks (`kerala_taluks_odbl.geojson`) & River Channels (`kerala_rivers_odbl.geojson`):**
  © OpenStreetMap contributors (`https://www.openstreetmap.org/copyright`), retrieved via Overpass API and licensed under the **Open Data Commons Open Database License (ODbL 1.0)**.
- **Kerala LSGD Grama Panchayats, Municipalities & Corporations (`kerala_lsgd_odbl.geojson`):**
  Derived from `opendatakerala/lsg-kerala-data` (`https://github.com/opendatakerala/lsg-kerala-data`), licensed under **ODbL 1.0** (OpenStreetMap contributors).
- **Centroid Terrain Elevation (`elev_m`):**
  Copernicus DEM 90m via Open-Meteo Elevation API (`https://open-meteo.com/en/docs/elevation-api`), **CC BY 4.0**.
- **Usage Scope & Limitation:**
  Sub-district polygons and low-elevation river-corridor flags (`elev_m <= 15 m`) show administrative zoom context and physical lowland exposure only. River-surge alert probabilities apply strictly at District or CWC Gauge scale and are not validated as per-village flood predictions.
"""
    with open(os.path.join(BOUND_DIR, "ATTRIBUTION_ODbL.md"), "w", encoding="utf-8") as f:
        f.write(attr)
    print("Done saving ODbL boundaries and attribution.")


if __name__ == "__main__":
    main()
