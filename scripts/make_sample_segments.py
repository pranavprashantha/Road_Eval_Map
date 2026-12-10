"""Make a SAMPLE road_segments.geojson for the StreetGrade map.

The roads are real (from OpenStreetMap), but the ratings are FAKE.
They are random numbers so the frontend has something to draw until
the real model output exists. The file follows BACKEND_CONTRACT.md.

Run from the project root:
    python3 scripts/make_sample_segments.py

Only uses the Python standard library.
"""

import json
import math
import os
import random
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone

# Central Austin. Overpass wants south,west,north,east.
SOUTH = 30.24
WEST = -97.77
NORTH = 30.31
EAST = -97.71

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
HEADERS = {
    "User-Agent": "streetgrade-sample-data/0.1",
    "Accept": "*/*",
}

HIGHWAY_TYPES = "motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PATH = os.path.join(SCRIPT_DIR, "..", "frontend", "public", "data", "road_segments.geojson")

# OSM smoothness tag -> our condition class
SMOOTHNESS_TO_CONDITION = {
    "excellent": "excellent",
    "good": "good",
    "intermediate": "fair",
    "bad": "poor",
    "very_bad": "critical",
    "horrible": "critical",
    "very_horrible": "critical",
    "impassable": "critical",
}

# score range (low, high) for each class
CONDITION_BANDS = {
    "excellent": (80, 100),
    "good": (60, 79),
    "fair": (40, 59),
    "poor": (20, 39),
    "critical": (0, 19),
}


def fetch_roads():
    """Ask Overpass for every road in the box. Returns the list of ways."""
    bbox = f"{SOUTH},{WEST},{NORTH},{EAST}"
    query = f"""
[out:json][timeout:90];
(
  way["highway"~"^({HIGHWAY_TYPES})(_link)?$"]({bbox});
);
out body geom;
"""
    body = urllib.parse.urlencode({"data": query}).encode("utf-8")
    request = urllib.request.Request(OVERPASS_URL, data=body, headers=HEADERS, method="POST")
    with urllib.request.urlopen(request, timeout=180) as response:
        data = json.loads(response.read().decode("utf-8"))

    ways = []
    for element in data["elements"]:
        if element["type"] == "way" and "geometry" in element and "nodes" in element:
            ways.append(element)
    return ways


def haversine_m(lon1, lat1, lon2, lat2):
    """Distance in metres between two points."""
    r = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def find_split_nodes(ways):
    """A node is a split point if 2+ ways use it, or one way uses it twice."""
    counts = {}
    for way in ways:
        for node_id in way["nodes"]:
            counts[node_id] = counts.get(node_id, 0) + 1
    split_nodes = set()
    for node_id in counts:
        if counts[node_id] >= 2:
            split_nodes.add(node_id)
    return split_nodes


def split_way(way, split_nodes):
    """Cut one way into pieces at the split nodes. Returns lists of [lon, lat]."""
    node_ids = way["nodes"]
    geometry = way["geometry"]
    pieces = []
    current = []
    for i in range(len(node_ids)):
        point = geometry[i]
        current.append([round(point["lon"], 6), round(point["lat"], 6)])
        is_end = i == len(node_ids) - 1
        if not is_end and i > 0 and node_ids[i] in split_nodes:
            pieces.append(current)
            current = [[round(point["lon"], 6), round(point["lat"], 6)]]
    pieces.append(current)

    good_pieces = []
    for piece in pieces:
        if len(piece) >= 2:
            good_pieces.append(piece)
    return good_pieces


def line_length(coords):
    total = 0.0
    for i in range(1, len(coords)):
        total += haversine_m(coords[i - 1][0], coords[i - 1][1], coords[i][0], coords[i][1])
    return total


def score_to_condition(score):
    if score >= 80:
        return "excellent"
    if score >= 60:
        return "good"
    if score >= 40:
        return "fair"
    if score >= 20:
        return "poor"
    return "critical"


def random_date_2025(rng):
    start = date(2025, 1, 1)
    return (start + timedelta(days=rng.randint(0, 364))).isoformat()


def make_images(rng, count, condition):
    images = []
    for i in range(min(count, 10)):
        # most photos agree with the segment, a few don't
        photo_condition = condition
        if rng.random() < 0.2:
            photo_condition = rng.choice(list(CONDITION_BANDS.keys()))
        images.append({
            "url": "/images/placeholder.svg",
            "condition": photo_condition,
            "confidence": round(rng.uniform(0.4, 0.98), 2),
            "captured_at": random_date_2025(rng),
        })
    return images


def main():
    rng = random.Random(42)

    print("Asking Overpass for roads...")
    ways = fetch_roads()
    # sort so the output is the same every run
    ways.sort(key=lambda w: w["id"])
    print("Ways:", len(ways))

    split_nodes = find_split_nodes(ways)

    features = []
    rated_count = 0
    for way in ways:
        tags = way.get("tags", {})
        smoothness = tags.get("smoothness")
        smooth_condition = SMOOTHNESS_TO_CONDITION.get(smoothness)

        # decide how this whole way is rated
        way_rated = True
        base_score = None
        if smooth_condition is None:
            if rng.random() < 0.25:
                way_rated = False
            else:
                base_score = rng.uniform(0, 100)

        for index, coords in enumerate(split_way(way, split_nodes)):
            condition = None
            score = None
            confidence = None
            image_count = 0
            images = []

            if way_rated:
                if smooth_condition is not None:
                    low, high = CONDITION_BANDS[smooth_condition]
                    score = rng.randint(low, high)
                else:
                    score = base_score + rng.uniform(-10, 10)
                    score = int(round(max(0, min(100, score))))
                condition = score_to_condition(score)
                image_count = rng.randint(1, 8)
                confidence = rng.uniform(0.4, 0.95)
                if image_count <= 2:
                    confidence = confidence * 0.7
                confidence = round(confidence, 2)
                images = make_images(rng, image_count, condition)
                rated_count += 1

            features.append({
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {
                    "segment_id": f"seg_{way['id']}_{index}",
                    "osm_way_id": way["id"],
                    "road_name": tags.get("name"),
                    "highway": tags.get("highway"),
                    "length_m": int(round(line_length(coords))),
                    "condition": condition,
                    "score": score,
                    "confidence": confidence,
                    "image_count": image_count,
                    "images": images,
                    "osm_smoothness": smoothness,
                },
            })

    output = {
        "type": "FeatureCollection",
        "metadata": {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model_version": "sample",
            "region": "Austin, TX (central, sample)",
            "bbox": [WEST, SOUTH, EAST, NORTH],
            "segment_count": len(features),
            "rated_count": rated_count,
            "sample": True,
        },
        "features": features,
    }

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, separators=(",", ":"))

    size_mb = os.path.getsize(OUTPUT_PATH) / (1024 * 1024)
    print("Segments:", len(features))
    print("Rated:", rated_count)
    print("Unrated:", len(features) - rated_count)
    print(f"Wrote {os.path.normpath(OUTPUT_PATH)} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
