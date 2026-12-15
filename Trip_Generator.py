"""
Generate realistic sample GPS trip data for the Seattle/Eastside area.

v1.1

Realism features:
- Trips follow actual roads (via OSRM routing between random endpoints)
- Variable sampling rate (~1 Hz with jitter, like real GPS loggers)
- GPS noise (~3-8 m typical, occasional larger spikes)
- Speed varies with road type, traffic, intersections, and stops
- Acceleration/deceleration is smooth (no teleporting)
- Occasional signal loss gaps (tunnels, urban canyons)
- Mix of trip types: commutes, errands, highway drives
- Multiple trips along overlapping corridors (for heatmap realism)
- Accidents
- Detours
- Consttuction Zones
"""

import csv
import math
import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import requests

# ============== CONFIG ==============
OSRM_URL       = "http://localhost:5000"
OUTPUT_CSV     = Path("trips10k30wacc.csv")
NUM_TRIPS      = 10000
SEED           = 41

# Bounding box roughly covering Seattle + Eastside (Bellevue, Redmond, Kirkland)
LAT_MIN, LAT_MAX = 47.55, 47.7
LON_MIN, LON_MAX = -122.35, -122.1

# Popular "anchor" points to make trips realistic (homes, offices, shopping)
# Many trips will start/end near these, creating natural overlap corridors.
ANCHORS = [
    (47.6062, -122.3321),  # Downtown Seattle
    (47.6101, -122.2015),  # Downtown Bellevue
    (47.6740, -122.1215),  # Redmond / Microsoft
    (47.6769, -122.2060),  # Kirkland
    (47.5480, -122.2750),  # West Seattle-ish / Mercer Island south
    (47.6205, -122.3493),  # Seattle Center
    #(47.7379, -122.2155),  # Bothell / Kenmore
    (47.5707, -122.1637),  # Renton / Newcastle
    #(47.6694, -122.3860),  # Ballard
    (47.6588, -122.3120),  # U District
]

# GPS / driving realism
SAMPLE_INTERVAL_S   = 3        # nominal 3 Hz
SAMPLE_JITTER_S     = 0.15     # timing jitter
GPS_NOISE_M         = 4.0      # typical std dev of position error
GPS_SPIKE_PROB      = 0.003    # chance of a big spike per sample
GPS_SPIKE_M         = 25.0     # spike magnitude
SIGNAL_LOSS_PROB    = 0.002    # chance per sample of dropping into a short gap
SIGNAL_LOSS_LEN     = (5, 30)  # gap length range in seconds

# Speed behavior (mph)
SPEED_LIMITS = {
    "residential": (20, 30),
    "arterial":    (30, 45),
    "highway":     (55, 70),
}
STOP_PROB_PER_KM    = 0.8      # avg number of stops per km (traffic lights etc.)
STOP_DURATION_S     = (5, 40)  # stop duration range
ACCEL_MPH_PER_S     = 4.5      # realistic acceleration
DECEL_MPH_PER_S     = 5.5      # realistic deceleration (braking harder)

# Disruption injection
DISRUPTIONS_ENABLED = True

# Each construction zone: location, active window, detour radius
CONSTRUCTION_ZONES = [
    {
        "lat": 47.6101, "lon": -122.2015,           # Downtown Bellevue
        "start": "2026-04-28 00:00:00",
        "end":   "2026-05-12 23:59:59",
        "radius_m": 200,                              # how close before forcing detour
        "detour_offset_m": 250,                       # how far around to route
    },
    {
        "lat": 47.6740, "lon": -122.1215,           # Redmond
        "start": "2026-04-28 06:00:00",
        "end":   "2026-05-12 18:00:00",
        "radius_m": 150,
        "detour_offset_m": 200,
    },
]

# Each accident: location, brief window, smaller detour
ACCIDENTS = [
    {
        "lat": 47.6588, "lon": -122.3120,           # U District
        "start": "2026-05-02 17:30:00",
        "end":   "2026-05-02 19:00:00",
        "radius_m": 100,
        "detour_offset_m": 150,
    },
    {
        "lat": 47.6062, "lon": -122.3321,           # Downtown Seattle
        "start": "2026-05-02 08:15:00",
        "end":   "2026-05-02 09:45:00",
        "radius_m": 120,
        "detour_offset_m": 180,
    },
]

# Random one-off detours
RANDOM_DETOUR_PROB = 0.05   # 5% of trips get a random small detour
# ====================================


random.seed(SEED)
np.random.seed(SEED)

from datetime import datetime

def parse_disruptions():
    """Parse string datetimes into datetime objects once."""
    out_construction = []
    for c in CONSTRUCTION_ZONES:
        out_construction.append({
            **c,
            "start_dt": datetime.fromisoformat(c["start"]),
            "end_dt":   datetime.fromisoformat(c["end"]),
        })
    out_accidents = []
    for a in ACCIDENTS:
        out_accidents.append({
            **a,
            "start_dt": datetime.fromisoformat(a["start"]),
            "end_dt":   datetime.fromisoformat(a["end"]),
        })
    return out_construction, out_accidents


def find_active_disruptions(route_coords, trip_time, constructions, accidents):
    """
    Return list of (disruption, route_index) for any disruptions affecting this trip:
    - Active during the trip's time window
    - Route passes within disruption.radius_m of disruption point
    """
    hits = []
    for d in constructions + accidents:
        if not (d["start_dt"] <= trip_time <= d["end_dt"]):
            continue
        # Find closest point on route to the disruption
        closest_idx = None
        closest_dist = float("inf")
        for i, (lat, lon) in enumerate(route_coords):
            dist = haversine_m(lat, lon, d["lat"], d["lon"])
            if dist < closest_dist:
                closest_dist = dist
                closest_idx = i
        if closest_dist <= d["radius_m"]:
            hits.append((d, closest_idx, closest_dist))
    return hits


def apply_detour(route_coords, disruption, hit_idx):
    """
    Modify route_coords to detour around the disruption.
    Approach: replace points within radius_m of disruption with a curved bypass
    that goes 'around' the disruption point perpendicular to the road direction.
    """
    if hit_idx is None or hit_idx <= 0 or hit_idx >= len(route_coords) - 1:
        return route_coords

    radius = disruption["radius_m"]
    offset = disruption["detour_offset_m"]
    d_lat, d_lon = disruption["lat"], disruption["lon"]

    # Find all points within disruption radius
    affected = []
    for i, (lat, lon) in enumerate(route_coords):
        if haversine_m(lat, lon, d_lat, d_lon) <= radius:
            affected.append(i)
    if not affected:
        return route_coords

    s, e = affected[0], affected[-1]
    if s <= 0 or e >= len(route_coords) - 1:
        return route_coords   # disruption at trip endpoint; skip

    # Vector from entry to exit point
    entry = route_coords[s - 1]
    exit_ = route_coords[e + 1]
    dx = exit_[0] - entry[0]
    dy = exit_[1] - entry[1]
    length = math.sqrt(dx * dx + dy * dy)
    if length == 0:
        return route_coords

    # Perpendicular unit vector
    perp_x = -dy / length
    perp_y = dx / length

    # Detour direction: pick the side AWAY from the disruption point
    # Vector from midpoint to disruption
    mid_lat = (entry[0] + exit_[0]) / 2
    mid_lon = (entry[1] + exit_[1]) / 2
    to_disruption_x = d_lat - mid_lat
    to_disruption_y = d_lon - mid_lon
    # If perpendicular is in same direction as disruption, flip it
    if perp_x * to_disruption_x + perp_y * to_disruption_y > 0:
        perp_x = -perp_x
        perp_y = -perp_y

    # Convert offset meters to degrees (approx)
    offset_deg = offset / 111_000.0

    # Build a 3-point arc: entry -> bypass_apex -> exit
    apex_lat = mid_lat + perp_x * offset_deg
    apex_lon = mid_lon + perp_y * offset_deg

    # Generate a smooth arc through entry, apex, exit using quadratic interpolation
    n_points = max(e - s + 1, 8)
    detour_pts = []
    for i in range(n_points):
        t = i / (n_points - 1)
        # Quadratic Bezier: (1-t)^2 * P0 + 2(1-t)t * P1 + t^2 * P2
        lat = (1 - t)**2 * entry[0] + 2 * (1 - t) * t * apex_lat + t**2 * exit_[0]
        lon = (1 - t)**2 * entry[1] + 2 * (1 - t) * t * apex_lon + t**2 * exit_[1]
        detour_pts.append((lat, lon))

    # Splice the detour into the route, replacing affected points
    new_route = route_coords[:s] + detour_pts + route_coords[e + 1:]
    return new_route


def apply_random_detour(route_coords):
    """Add a small random deviation somewhere in the middle of the trip."""
    if len(route_coords) < 20:
        return route_coords
    # Pick a random spot 25-75% of the way through
    idx = random.randint(len(route_coords) // 4, 3 * len(route_coords) // 4)
    span = random.randint(5, 12)
    s = max(1, idx - span // 2)
    e = min(len(route_coords) - 2, idx + span // 2)

    entry = route_coords[s - 1]
    exit_ = route_coords[e + 1]
    dx = exit_[0] - entry[0]
    dy = exit_[1] - entry[1]
    length = math.sqrt(dx * dx + dy * dy)
    if length == 0:
        return route_coords

    perp_x = -dy / length
    perp_y = dx / length
    side = random.choice([-1, 1])

    offset_m = random.uniform(60, 150)
    offset_deg = offset_m / 111_000.0
    apex_lat = (entry[0] + exit_[0]) / 2 + perp_x * offset_deg * side
    apex_lon = (entry[1] + exit_[1]) / 2 + perp_y * offset_deg * side

    n_points = e - s + 1
    detour_pts = []
    for i in range(n_points):
        t = i / max(n_points - 1, 1)
        lat = (1 - t)**2 * entry[0] + 2 * (1 - t) * t * apex_lat + t**2 * exit_[0]
        lon = (1 - t)**2 * entry[1] + 2 * (1 - t) * t * apex_lon + t**2 * exit_[1]
        detour_pts.append((lat, lon))

    return route_coords[:s] + detour_pts + route_coords[e + 1:]


def pick_endpoint(near_anchor_prob=0.7):
    """Pick a random endpoint, biased toward anchor points."""
    if random.random() < near_anchor_prob:
        base_lat, base_lon = random.choice(ANCHORS)
        # Scatter within ~1 km of the anchor
        lat = base_lat + np.random.normal(0, 0.008)
        lon = base_lon + np.random.normal(0, 0.012)
    else:
        lat = random.uniform(LAT_MIN, LAT_MAX)
        lon = random.uniform(LON_MIN, LON_MAX)
    return lat, lon


def osrm_route(lat1, lon1, lat2, lon2):
    """Get a driving route from OSRM. Returns list of (lat, lon) and total distance (m)."""
    url = (f"{OSRM_URL}/route/v1/driving/"
           f"{lon1:.6f},{lat1:.6f};{lon2:.6f},{lat2:.6f}")
    params = {"geometries": "geojson", "overview": "full", "steps": "false"}
    try:
        r = requests.get(url, params=params, timeout=15)
        r.raise_for_status()
        data = r.json()
        if data.get("code") != "Ok" or not data.get("routes"):
            return None, 0
        route = data["routes"][0]
        coords = [(lat, lon) for lon, lat in route["geometry"]["coordinates"]]
        dist_m = float(route["distance"])
        return coords, dist_m
    except Exception as e:
        print(f"  OSRM route error: {e}")
        return None, 0


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def classify_road(dist_m):
    """Guess road type from total route distance (crude but effective)."""
    if dist_m < 3000:
        return "residential"
    elif dist_m < 12000:
        return "arterial"
    return "highway"


def interpolate_along_route(route_coords, distance_m):
    """Given a route and a cumulative distance, return the (lat, lon) at that distance."""
    cum = 0.0
    for i in range(len(route_coords) - 1):
        a, b = route_coords[i], route_coords[i + 1]
        seg = haversine_m(a[0], a[1], b[0], b[1])
        if cum + seg >= distance_m:
            if seg == 0:
                return a
            t = (distance_m - cum) / seg
            lat = a[0] + t * (b[0] - a[0])
            lon = a[1] + t * (b[1] - a[1])
            return lat, lon
        cum += seg
    return route_coords[-1]


def add_gps_noise(lat, lon):
    """Apply Gaussian noise plus occasional spike."""
    # ~1 degree latitude ≈ 111_000 m
    noise_m = GPS_SPIKE_M if random.random() < GPS_SPIKE_PROB else GPS_NOISE_M
    dlat = np.random.normal(0, noise_m) / 111_000.0
    # Longitude scale depends on latitude
    dlon = np.random.normal(0, noise_m) / (111_000.0 * math.cos(math.radians(lat)))
    return lat + dlat, lon + dlon


def simulate_trip(trip_id, start_time):
    """Simulate one trip; return list of (trip_id, timestamp, lat, lon, speed_mph)."""
    # Pick endpoints
    for _ in range(5):
        lat1, lon1 = pick_endpoint()
        lat2, lon2 = pick_endpoint()
        if haversine_m(lat1, lon1, lat2, lon2) > 1500:  # at least 1.5 km apart
            break

    route, total_dist = osrm_route(lat1, lon1, lat2, lon2)
    if route is None or total_dist < 500:
        return []
    
    if DISRUPTIONS_ENABLED:
        constructions, accidents = parse_disruptions()
        hits = find_active_disruptions(route, start_time, constructions, accidents)
        for disruption, hit_idx, dist in hits:
            kind = "construction" if disruption in constructions else "accident"
            print(f"  {trip_id}: routing around {kind} at "
                  f"({disruption['lat']:.4f}, {disruption['lon']:.4f}) "
                  f"(closest approach {dist:.0f}m)")
            route = apply_detour(route, disruption, hit_idx)

        # Recalculate total_dist after detours (slightly inaccurate but OK)
        total_dist = sum(
            haversine_m(route[i][0], route[i][1], route[i+1][0], route[i+1][1])
            for i in range(len(route) - 1)
        )

        # Random one-off detour
        if random.random() < RANDOM_DETOUR_PROB:
            print(f"  {trip_id}: random detour applied")
            route = apply_random_detour(route)
            total_dist = sum(
                haversine_m(route[i][0], route[i][1], route[i+1][0], route[i+1][1])
                for i in range(len(route) - 1)
            )

    road_type = classify_road(total_dist)
    sp_min, sp_max = SPEED_LIMITS[road_type]
    cruise_speed = random.uniform(sp_min, sp_max)

    # Generate planned stops along the route (traffic lights, stop signs)
    n_stops = np.random.poisson(STOP_PROB_PER_KM * total_dist / 1000)
    stop_distances = sorted(random.uniform(100, total_dist - 100) for _ in range(n_stops))
    # Initialize last-known position for stop sampling
    lat_last, lon_last = route[0]

    samples = []
    t = start_time
    dist = 0.0
    speed = 0.0  # mph
    stop_idx = 0
    stopping_for = 0.0  # seconds remaining in a stop

    MPH_TO_MPS = 0.44704

    max_iters = 20_000
    for _ in range(max_iters):
        if dist >= total_dist - 1.0:
            break

        # --- Decide target speed ---
        if stopping_for > 0:
            speed = 0.0
            stopping_for -= SAMPLE_INTERVAL_S
            # Don't emit redundant zero-speed points every tick at a stop;
            # emit one and skip ahead
            if stopping_for > SAMPLE_INTERVAL_S:
                t += timedelta(seconds=SAMPLE_INTERVAL_S)
                samples.append((
                    trip_id, t.strftime("%Y-%m-%d %H:%M:%S"),
                    round(lat_last, 6), round(lon_last, 6), 0.0,
                ))
                continue
        else:
            # Correct braking distance in meters:
            #   v (m/s) = speed_mph * MPH_TO_MPS
            #   a (m/s²) = DECEL_MPH_PER_S * MPH_TO_MPS
            #   brake_dist = v² / (2a)
            v_mps = speed * MPH_TO_MPS
            a_mps2 = DECEL_MPH_PER_S * MPH_TO_MPS
            brake_dist = (v_mps ** 2) / (2 * a_mps2) if a_mps2 > 0 else 0.0

            # Approach next stop?
            approaching_stop = False
            if stop_idx < len(stop_distances):
                remaining = stop_distances[stop_idx] - dist
                if 0 < remaining < brake_dist + 8:
                    approaching_stop = True
                    speed = max(0, speed - DECEL_MPH_PER_S * SAMPLE_INTERVAL_S)
                    if remaining < 3 and speed < 3:
                        speed = 0.0
                        stopping_for = random.uniform(*STOP_DURATION_S)
                        stop_idx += 1

            if not approaching_stop:
                target = max(5.0, cruise_speed + np.random.normal(0, 2.5))
                if speed < target:
                    speed = min(target, speed + ACCEL_MPH_PER_S * SAMPLE_INTERVAL_S)
                else:
                    speed = max(target * 0.9,
                                speed - DECEL_MPH_PER_S * SAMPLE_INTERVAL_S * 0.3)

        # --- Advance time and distance ---
        dt = max(0.3, SAMPLE_INTERVAL_S + np.random.normal(0, SAMPLE_JITTER_S))
        step_m = speed * MPH_TO_MPS * dt

        # Guarantee forward progress: if stuck at ~0 speed far from any stop, unstick
        if step_m < 0.1 and stopping_for <= 0:
            speed = max(speed, 5.0)
            step_m = speed * MPH_TO_MPS * dt

        dist = min(dist + step_m, total_dist)

        lat, lon = interpolate_along_route(route, dist)
        lat, lon = add_gps_noise(lat, lon)
        lat_last, lon_last = lat, lon

        # Signal loss
        if random.random() < SIGNAL_LOSS_PROB:
            gap = random.uniform(*SIGNAL_LOSS_LEN)
            t += timedelta(seconds=gap)
            dist = min(dist + speed * MPH_TO_MPS * gap, total_dist)
            continue

        samples.append((
            trip_id,
            t.strftime("%Y-%m-%d %H:%M:%S"),
            round(lat, 6),
            round(lon, 6),
            round(max(0, speed + np.random.normal(0, 0.5)), 1),
        ))
        t += timedelta(seconds=dt)

    # --- Sanity check: reject degenerate trips ---
    if len(samples) < 20:
        return []

    lats = np.array([s[2] for s in samples])
    lons = np.array([s[3] for s in samples])
    spread_m = haversine_m(lats.min(), lons.min(), lats.max(), lons.max())
    if spread_m < 300:
        # All points within 300 m = degenerate trip
        return []

    # Reject if point density is unreasonably high (>5 pts per meter of route)
    if len(samples) / max(total_dist, 1) > 5:
        return []

    return samples

import json

def write_disruption_metadata(path: Path = Path("disruptions.json")):
    """Write injected disruptions to a sidecar file for the visualizer to load."""
    if not DISRUPTIONS_ENABLED:
        # Write empty file so visualizer knows there are no disruptions
        with open(path, "w") as f:
            json.dump({"constructions": [], "accidents": []}, f)
        return

    payload = {
        "constructions": [
            {
                "lat": c["lat"],
                "lon": c["lon"],
                "start": c["start"],
                "end": c["end"],
                "radius_m": c["radius_m"],
                "detour_offset_m": c["detour_offset_m"],
            }
            for c in CONSTRUCTION_ZONES
        ],
        "accidents": [
            {
                "lat": a["lat"],
                "lon": a["lon"],
                "start": a["start"],
                "end": a["end"],
                "radius_m": a["radius_m"],
                "detour_offset_m": a["detour_offset_m"],
            }
            for a in ACCIDENTS
        ],
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {len(payload['constructions'])} constructions, "
          f"{len(payload['accidents'])} accidents -> {path}")



def main():
    print(f"Generating {NUM_TRIPS} trips...")
    all_rows = []
    base_time = datetime(2026, 4, 20, 8, 0, 0)

    for i in range(NUM_TRIPS):
        trip_id = f"TRIP_{i:05d}"
        # Spread start times across several days, weighted toward commute hours
        day_offset = random.randint(0, 30) #modified to reduce bc processing is crazy
        hour = random.choices(
            range(24),
            weights=[1, 1, 1, 1, 1, 2, 5, 10, 12, 8, 5, 5, 6, 5, 5, 6, 8, 12, 10, 6, 4, 3, 2, 1],
        )[0]
        minute = random.randint(0, 59)
        start = base_time + timedelta(days=day_offset, hours=hour - 7, minutes=minute)

        rows = simulate_trip(trip_id, start)
        if rows:
            print(f"  {trip_id}: {len(rows)} points")
            all_rows.extend(rows)
        else:
            print(f"  {trip_id}: skipped (routing failed)")

    with open(OUTPUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trip_id", "timestamp", "latitude", "longitude", "speed_mph"])
        w.writerows(all_rows)

    print(f"\nWrote {len(all_rows):,} rows across {NUM_TRIPS} trips -> {OUTPUT_CSV}")
    write_disruption_metadata()


if __name__ == "__main__":
    main()