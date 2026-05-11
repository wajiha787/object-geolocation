"""
==============================================================================
  TEST SUITE — Drone Ray-Ground Intersection Geolocation
==============================================================================
  Tests designed to VERIFY correctness with known expected answers.
  Each test has a clear "ground truth" we can reason about geometrically.
==============================================================================
"""

import math
from geographiclib.geodesic import Geodesic
from drone_geolocation import (
    compute_hfov_vfov, pixel_to_angles, compute_alpha,
    compute_beta, flat_ground_distance, compute_true_agl,
    compute_azimuth, geodesic_direct, dem_correction,
    compute_object_gps
)

geod = Geodesic.WGS84

def distance_between(lat1, lon1, lat2, lon2):
    return geod.Inverse(lat1, lon1, lat2, lon2)["s12"]

def run_test(name, params, expected_description, 
             expected_max_error_m=None,
             expected_lat=None, expected_lon=None,
             expected_distance_from_drone=None,
             expected_azimuth_approx=None):
    
    print(f"\n{'━'*65}")
    print(f"  🧪 TEST: {name}")
    print(f"{'━'*65}")
    print(f"  Expected : {expected_description}")
    
    lat, lon = compute_object_gps(params, use_dem=False, verbose=False)
    dist_from_drone = distance_between(
        params["drone_lat"], params["drone_lon"], lat, lon
    )
    
    print(f"  Result   : Lat={lat:.8f}°,  Lon={lon:.8f}°")
    print(f"  Distance from drone : {dist_from_drone:.4f} m")
    
    passed = True
    
    # Check 1: Expected lat/lon
    if expected_lat is not None and expected_lon is not None:
        err = distance_between(lat, lon, expected_lat, expected_lon)
        status = "✅" if err < (expected_max_error_m or 1.0) else "❌"
        print(f"  {status} Lat/Lon error from expected: {err:.4f} m  "
              f"(tolerance: {expected_max_error_m or 1.0} m)")
        if err >= (expected_max_error_m or 1.0):
            passed = False

    # Check 2: Expected distance from drone
    if expected_distance_from_drone is not None:
        err = abs(dist_from_drone - expected_distance_from_drone)
        tol = expected_max_error_m or 1.0
        status = "✅" if err < tol else "❌"
        print(f"  {status} Distance error: {err:.4f} m  "
              f"(expected ~{expected_distance_from_drone:.2f} m, tolerance: {tol} m)")
        if err >= tol:
            passed = False

    print(f"  {'✅ PASS' if passed else '❌ FAIL'}")
    return passed, lat, lon


# ─────────────────────────────────────────────────────────────────────────────
# BASE PARAMS (flat terrain, no DEM offset)
# ─────────────────────────────────────────────────────────────────────────────
BASE = {
    "drone_lat":             33.6844,
    "drone_lon":             73.0479,
    "relative_altitude":     50.0,
    "gimbal_pitch":         -90.0,
    "gimbal_yaw":             0.0,
    "gimbal_roll":            0.0,
    "fov_diagonal":          84.0,
    "img_width":            5472,
    "img_height":           3648,
    "u":                   2736.0,    # exact centre
    "v":                   1824.0,    # exact centre
    "home_lat":              33.6844,
    "home_lon":              73.0479,
    "home_elevation_dem":   500.0,
    "nadir_elevation_dem":  500.0,
    "target_elevation_dem": 500.0,
}

import copy
def p(**overrides):
    params = copy.deepcopy(BASE)
    params.update(overrides)
    return params


print("\n" + "="*65)
print("  DRONE GEOLOCATION — CORRECTNESS TEST SUITE")
print("="*65)

results = []

# ─────────────────────────────────────────────────────────────────────────────
# TEST 1: NADIR — Camera straight down, pixel at dead centre
# Expected: Object lat/lon == Drone lat/lon  (object is directly below)
# ─────────────────────────────────────────────────────────────────────────────
ok, lat, lon = run_test(
    name = "NADIR — Straight down, centre pixel",
    params = p(gimbal_pitch=-90, u=2736, v=1824),
    expected_description = "Object directly below drone → same lat/lon as drone",
    expected_lat         = BASE["drone_lat"],
    expected_lon         = BASE["drone_lon"],
    expected_max_error_m = 1.5,   # tiny numeric tolerance
)
results.append(("NADIR centre pixel", ok))


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2: PURE NORTH — Camera straight down, pixel at top centre
# Yaw=0 (north), pixel is at top of image = object is NORTH of nadir
# Expected: lat > drone_lat, lon ≈ drone_lon
# ─────────────────────────────────────────────────────────────────────────────
hfov, vfov = compute_hfov_vfov(84, 5472, 3648)
# At pitch=-90, top of image = north direction
# pixel at top centre = u=centre, v=0
ok, lat, lon = run_test(
    name = "NORTH OFFSET — Nadir shot, pixel at top-centre (north)",
    params = p(gimbal_pitch=-90, gimbal_yaw=0, u=2736, v=0),
    expected_description = "Object north of drone → lat > drone_lat, lon ≈ drone_lon",
)
print(f"  Lat diff from drone: {(lat - BASE['drone_lat'])*111320:.2f} m north")
print(f"  Lon diff from drone: {(lon - BASE['drone_lon'])*111320*math.cos(math.radians(BASE['drone_lat'])):.2f} m east")
north_ok = lat > BASE["drone_lat"]
lon_ok   = abs(lon - BASE["drone_lon"]) < 0.00001
status = "✅" if (north_ok and lon_ok) else "❌"
print(f"  {status} lat > drone_lat: {north_ok},  lon ≈ drone_lon: {lon_ok}")
results.append(("North offset pixel", north_ok and lon_ok))


# ─────────────────────────────────────────────────────────────────────────────
# TEST 3: KNOWN GEOMETRY — 45° pitch, AGL=50m
# tan(45°) = 1.0  → forward distance y = AGL = 50m exactly
# Camera pointing north (yaw=0), pixel at image centre
# Expected: object is exactly 50m north of drone
# ─────────────────────────────────────────────────────────────────────────────
# At pitch=-45, phi=45, pixel at centre → tau = VFOV/2
# angle_from_centre = VFOV/2 - VFOV/2 = 0
# alpha = phi + 0 = 45°
# y = 50 * tan(45°) = 50.0m exactly
ok, lat, lon = run_test(
    name = "45° PITCH — AGL=50m, centre pixel, yaw=0 (north)",
    params = p(gimbal_pitch=-45, gimbal_yaw=0, 
               relative_altitude=50,
               u=2736, v=1824),  # dead centre
    expected_description = "y = 50*tan(45°) = 50.0m north of drone",
    expected_distance_from_drone = 50.0,
    expected_max_error_m = 1.0,
)
results.append(("45deg pitch 50m", ok))


# ─────────────────────────────────────────────────────────────────────────────
# TEST 4: KNOWN GEOMETRY — 60° pitch, AGL=50m
# tan(60°) = √3 ≈ 1.7321  → y = 50 * 1.7321 = 86.60m
# ─────────────────────────────────────────────────────────────────────────────
expected_y_60 = 50.0 * math.tan(math.radians(60))
ok, lat, lon = run_test(
    name = "60° PITCH — AGL=50m, centre pixel, yaw=0",
    params = p(gimbal_pitch=-30, gimbal_yaw=0,   # pitch=-30 → phi=60
               relative_altitude=50,
               u=2736, v=1824),
    expected_description = f"y = 50*tan(60°) = {expected_y_60:.2f}m north of drone",
    expected_distance_from_drone = expected_y_60,
    expected_max_error_m = 1.0,
)
results.append(("60deg pitch 86.6m", ok))


# ─────────────────────────────────────────────────────────────────────────────
# TEST 5: KNOWN GEOMETRY — 30° pitch, AGL=50m
# tan(30°) = 1/√3 ≈ 0.5774  → y = 50 * 0.5774 = 28.87m
# ─────────────────────────────────────────────────────────────────────────────
expected_y_30 = 50.0 * math.tan(math.radians(30))
ok, lat, lon = run_test(
    name = "30° PITCH — AGL=50m, centre pixel, yaw=0",
    params = p(gimbal_pitch=-60, gimbal_yaw=0,   # pitch=-60 → phi=30
               relative_altitude=50,
               u=2736, v=1824),
    expected_description = f"y = 50*tan(30°) = {expected_y_30:.2f}m north of drone",
    expected_distance_from_drone = expected_y_30,
    expected_max_error_m = 1.0,
)
results.append(("30deg pitch 28.87m", ok))


# ─────────────────────────────────────────────────────────────────────────────
# TEST 6: YAW DIRECTIONS — camera nadir, pixel top-centre
# Rotate yaw through 0/90/180/270 → object should be N/E/S/W
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'━'*65}")
print(f"  🧪 TEST: YAW ROTATION — N/E/S/W directions")
print(f"{'━'*65}")
print(f"  Expected: object moves N→E→S→W as yaw rotates 0→90→180→270")

directions = {
    0:   ("North", lambda la,lo: la > BASE["drone_lat"] and abs(lo-BASE["drone_lon"])<0.0001),
    90:  ("East",  lambda la,lo: lo > BASE["drone_lon"] and abs(la-BASE["drone_lat"])<0.0001),
    180: ("South", lambda la,lo: la < BASE["drone_lat"] and abs(lo-BASE["drone_lon"])<0.0001),
    270: ("West",  lambda la,lo: lo < BASE["drone_lon"] and abs(la-BASE["drone_lat"])<0.0001),
}

yaw_all_pass = True
for yaw, (label, check) in directions.items():
    lat, lon = compute_object_gps(
        p(gimbal_pitch=-90, gimbal_yaw=yaw, u=2736, v=0),  # top-centre pixel
        use_dem=False, verbose=False
    )
    ok = check(lat, lon)
    status = "✅" if ok else "❌"
    print(f"  {status} Yaw={yaw:3d}° → Expected {label:5s} → "
          f"Lat={lat:.6f}, Lon={lon:.6f}")
    if not ok:
        yaw_all_pass = False

results.append(("Yaw N/E/S/W directions", yaw_all_pass))


# ─────────────────────────────────────────────────────────────────────────────
# TEST 7: ALTITUDE SCALING — double the AGL, distance should double
# At pitch=-45, centre pixel: y = AGL * tan(45°) = AGL * 1.0
# So y at 100m should be 2x y at 50m
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'━'*65}")
print(f"  🧪 TEST: ALTITUDE SCALING — double AGL = double distance")
print(f"{'━'*65}")

lat50, lon50 = compute_object_gps(
    p(gimbal_pitch=-45, gimbal_yaw=0, relative_altitude=50, u=2736, v=1824),
    use_dem=False, verbose=False
)
lat100, lon100 = compute_object_gps(
    p(gimbal_pitch=-45, gimbal_yaw=0, relative_altitude=100, u=2736, v=1824),
    use_dem=False, verbose=False
)

d50  = distance_between(BASE["drone_lat"], BASE["drone_lon"], lat50,  lon50)
d100 = distance_between(BASE["drone_lat"], BASE["drone_lon"], lat100, lon100)
ratio = d100 / d50

print(f"  AGL=50m  → distance = {d50:.3f} m")
print(f"  AGL=100m → distance = {d100:.3f} m")
print(f"  Ratio    = {ratio:.4f}  (expected 2.0000)")
scale_ok = abs(ratio - 2.0) < 0.01
status = "✅" if scale_ok else "❌"
print(f"  {status} Ratio ≈ 2.0: {scale_ok}")
results.append(("Altitude scaling 2x", scale_ok))


# ─────────────────────────────────────────────────────────────────────────────
# TEST 8: SYMMETRY — pixel left of centre vs right of centre
# Same distance from drone, mirrored azimuth
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'━'*65}")
print(f"  🧪 TEST: LEFT/RIGHT SYMMETRY — equal but mirrored")
print(f"{'━'*65}")

cx = 2736  # image centre x
offset = 500  # pixels offset from centre

lat_left,  lon_left  = compute_object_gps(
    p(gimbal_pitch=-45, gimbal_yaw=0, u=cx-offset, v=1824),
    use_dem=False, verbose=False
)
lat_right, lon_right = compute_object_gps(
    p(gimbal_pitch=-45, gimbal_yaw=0, u=cx+offset, v=1824),
    use_dem=False, verbose=False
)

d_left  = distance_between(BASE["drone_lat"], BASE["drone_lon"], lat_left,  lon_left)
d_right = distance_between(BASE["drone_lat"], BASE["drone_lon"], lat_right, lon_right)
lat_diff = abs(lat_left - lat_right)
lon_sym  = abs((lon_left  - BASE["drone_lon"]) + (lon_right - BASE["drone_lon"]))

print(f"  Left  pixel (u={cx-offset}): dist={d_left:.3f}m, "
      f"Lat={lat_left:.7f}, Lon={lon_left:.7f}")
print(f"  Right pixel (u={cx+offset}): dist={d_right:.3f}m, "
      f"Lat={lat_right:.7f}, Lon={lon_right:.7f}")
print(f"  Lat difference (should be ~0): {lat_diff*111320:.4f} m")
print(f"  Lon symmetry  (offsets should cancel): {lon_sym*111320:.4f} m")

sym_ok = (abs(d_left - d_right) < 0.01) and (lat_diff < 0.000001)
status = "✅" if sym_ok else "❌"
print(f"  {status} Symmetric: distances equal={abs(d_left-d_right)<0.01}, "
      f"lats equal={lat_diff < 0.000001}")
results.append(("Left/Right symmetry", sym_ok))


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n\n{'═'*65}")
print(f"  FINAL TEST SUMMARY")
print(f"{'═'*65}")
passed = sum(1 for _, ok in results if ok)
total  = len(results)
for name, ok in results:
    print(f"  {'✅ PASS' if ok else '❌ FAIL'}  —  {name}")
print(f"\n  Result: {passed}/{total} tests passed")
print(f"{'═'*65}\n")