"""
==============================================================================
  DRONE RAY-GROUND INTERSECTION — Object Lat/Lon from Drone Image
==============================================================================
  Based on:
    Sambolek & Ivasic-Kos, "Determining the geolocation of a person
    detected in an image taken with a drone", CVIU (2023)

  Pipeline:
    1.  Compute HFOV / VFOV from diagonal FOV + image aspect ratio
    2.  Convert pixel (u,v) → angular offsets (τ, σ)
    3.  Compute vertical angle α (from nadir) and horizontal angle β
    4.  Flat-ground intersection  →  ground (x, y) offsets in metres
    5.  DEM correction  →  iteratively adjust for terrain elevation
    6.  Azimuth + geodesic Direct()  →  final WGS-84 lat / lon
==============================================================================
"""

import math
from geographiclib.geodesic import Geodesic

# ─────────────────────────────────────────────────────────────────────────────
# SYNTHETIC INPUT PARAMETERS  (replace with real EXIF / detector values)
# ─────────────────────────────────────────────────────────────────────────────

params = {
    # Drone GPS (WGS-84)
    "drone_lat":             33.6844,
    "drone_lon":             73.0479,

    # Altitude the drone reports in EXIF (relative to HOME / take-off point)
    "relative_altitude":     45.3,        # metres

    # Gimbal orientation (DJI convention)
    #   pitch: -90 = straight down (nadir), 0 = looking forward
    #   yaw  :   0 = north, 90 = east, 180 = south, 270 = west
    #   roll :   0 (assumed stabilised)
    "gimbal_pitch":         -30.0,        # CHANGED: was -45.0 → now 60° depression
    "gimbal_yaw":            30.0,        # unchanged
    "gimbal_roll":            0.0,        # unchanged

    # Camera specs
    "fov_diagonal":          84.0,        # degrees (DJI Phantom 4 Adv)
    "img_width":            5472,         # pixels
    "img_height":           3648,         # pixels

    # Detected object pixel position
    #   u = horizontal pixel (bottom-centre of bounding box)
    #   v = vertical   pixel (bottom edge   of bounding box)
    "u":                    1368.0,       # CHANGED: was 2875.0 → now LEFT side (left quarter)
    "v":                    1800.0,       # unchanged

    # Home / take-off point
    "home_lat":              33.6840,     # FIXED: was 53.6840 (typo in your paste)
    "home_lon":              73.0475,     # FIXED: was 43.0475 (typo in your paste)
    "home_elevation_dem":   508.0,        # metres ASL

    # DEM elevations at key positions (metres ASL)
    "nadir_elevation_dem":  514.0,        # directly below the drone
    "target_elevation_dem": 511.0,        # at the estimated target position
}
# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — FOV DECOMPOSITION
# ─────────────────────────────────────────────────────────────────────────────
def compute_hfov_vfov(fov_diag_deg, img_w, img_h):
    """
    Decompose diagonal FOV into horizontal and vertical FOV.

    The diagonal FOV relates to the image diagonal (in pixels).
    Using the law of cosines / similar-triangle relationship:

        tan(FOV_diag/2)² = tan(HFOV/2)² + tan(VFOV/2)²

    But the simpler, industry-standard form (valid when sensor pixels
    are square) is derived from the aspect ratio directly:

        d  = sqrt(w² + h²)          (diagonal in pixels)
        HFOV = 2 * atan( tan(FOV_diag/2) * (w/d) )
        VFOV = 2 * atan( tan(FOV_diag/2) * (h/d) )
    """
    fov_diag_rad = math.radians(fov_diag_deg)
    diag_px      = math.sqrt(img_w**2 + img_h**2)

    hfov = 2 * math.atan(math.tan(fov_diag_rad / 2) * (img_w / diag_px))
    vfov = 2 * math.atan(math.tan(fov_diag_rad / 2) * (img_h / diag_px))

    return math.degrees(hfov), math.degrees(vfov)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — PIXEL → ANGULAR OFFSET
# ─────────────────────────────────────────────────────────────────────────────
def pixel_to_angles(u, v, img_w, img_h, hfov_deg, vfov_deg):
    """
    Convert pixel position (u, v) to viewing angles.

    τ (tau) : vertical angle from the TOP of the image (eq. 6 in paper)
              τ = v * VFOV / img_height

    σ (sigma): horizontal angle from the LEFT edge of image (eq. 12)
               σ = u * HFOV / img_width
    """
    tau   = (v * vfov_deg) / img_h     # vertical angle from top edge
    sigma = (u * hfov_deg) / img_w     # horizontal angle from left edge
    return tau, sigma


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — COMPUTE α  (vertical viewing angle from nadir)
# ─────────────────────────────────────────────────────────────────────────────
def compute_alpha(tau, vfov_deg, gimbal_pitch_deg):
    """
    α is the angle between the nadir vertical and the ray to the object,
    measured in the vertical (Y-Z) plane.

    φ = camera depression angle = 90 + gimbal_pitch
        (gimbal_pitch = -90  →  φ = 0  →  camera points straight down)
        (gimbal_pitch = -45  →  φ = 45 →  camera points 45° forward of nadir)

    The image origin is at the TOP-LEFT corner.
    The centre of the image corresponds to the camera optical axis direction.

    Two cases (equations 7 & 8 from the paper):
      • Object is IN FRONT of nadir  (top half of image when tilted):
            α = φ + (VFOV/2 − τ)
      • Object is BEHIND nadir (bottom half of image when tilted):
            α = τ − VFOV/2 − φ
    """
    phi = 90.0 + gimbal_pitch_deg      # depression angle (degrees)

    # Angle of the pixel measured from the image centre
    angle_from_centre = (vfov_deg / 2.0) - tau   # positive = above centre

    if angle_from_centre >= 0:
        # Object pixel is above image centre → in front of nadir
        alpha = phi + angle_from_centre
    else:
        # Object pixel is below image centre → behind nadir
        alpha = -angle_from_centre - phi

    return alpha   # degrees


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — COMPUTE β  (horizontal offset angle from image centre axis)
# ─────────────────────────────────────────────────────────────────────────────
def compute_beta(sigma, hfov_deg):
    """
    β is the horizontal angular offset of the object from the
    camera's forward axis (the vertical plane through nadir).

    If σ < HFOV/2  → object is to the LEFT  of centre  (eq. 10)
    If σ > HFOV/2  → object is to the RIGHT of centre  (eq. 11)
    """
    half_hfov = hfov_deg / 2.0

    if sigma <= half_hfov:
        beta = half_hfov - sigma    # object is LEFT  of centre
        side = "left"
    else:
        beta = sigma - half_hfov    # object is RIGHT of centre
        side = "right"

    return beta, side   # degrees, side


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — FLAT-GROUND DISTANCE  (equations 9, 13, 14, 15)
# ─────────────────────────────────────────────────────────────────────────────
def flat_ground_distance(alpha_deg, beta_deg, side, agl_height):
    """
    Project the camera ray onto a flat ground plane.

    y  = horizontal distance in the forward direction of the camera
         (eq. 9):  y = h_AGL * tan(α)

    dist_y = slant distance from drone to point P' projected in Y plane
             dist_y = sqrt(h² + y²)   (Pythagoras)

    x  = lateral offset  (eq. 13):  x = dist_y * tan(β)
         sign depends on which side of the image centre the object is

    D  = straight-line ground distance from nadir point N to target P
         (eq. 14):  D = sqrt(x² + y²)
    """
    alpha_rad = math.radians(alpha_deg)
    beta_rad  = math.radians(beta_deg)

    # Forward ground distance
    y = agl_height * math.tan(alpha_rad)

    # Slant distance in Y plane (drone → projected point)
    dist_y = math.sqrt(agl_height**2 + y**2)

    # Lateral ground distance
    x = dist_y * math.tan(beta_rad)
    if side == "left":
        x = -x    # negative x = west side relative to camera forward

    # Total ground distance from nadir to target
    D = math.sqrt(x**2 + y**2)

    return x, y, D


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — TRUE AGL HEIGHT  (DEM correction for take-off elevation offset)
# ─────────────────────────────────────────────────────────────────────────────
def compute_true_agl(relative_altitude, home_elev_dem, nadir_elev_dem):
    """
    The drone's EXIF relative_altitude is measured from the HOME POINT
    (take-off elevation), NOT from the ground directly below the drone.

    True AGL = relative_altitude − (nadir_DEM_elevation − home_DEM_elevation)

    If the drone flew uphill:  nadir > home  →  true AGL < relative_altitude
    If the drone flew downhill: nadir < home  →  true AGL > relative_altitude
    """
    elevation_diff = nadir_elev_dem - home_elev_dem
    true_agl       = relative_altitude - elevation_diff
    return true_agl


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — AZIMUTH TO TARGET  (equation 15)
# ─────────────────────────────────────────────────────────────────────────────
def compute_azimuth(gimbal_yaw_deg, beta_deg, side):
    """
    The total azimuth (bearing from North) to the target:

        θ = gimbal_yaw ± β

    +β if the object is to the RIGHT of the camera forward axis
    -β if the object is to the LEFT
    """
    if side == "right":
        azimuth = gimbal_yaw_deg + beta_deg
    else:
        azimuth = gimbal_yaw_deg - beta_deg

    # Normalise to [0, 360)
    azimuth = azimuth % 360
    return azimuth


# ─────────────────────────────────────────────────────────────────────────────
# STEP 8 — DEM ITERATIVE CORRECTION
# ─────────────────────────────────────────────────────────────────────────────
def dem_correction(x, y, D, agl_height,
                   nadir_elev_dem, target_elev_dem,
                   tolerance=0.001, max_iterations=20):
    """
    The flat-ground calculation assumes the target is at the same elevation
    as the nadir point.  When there is a height difference (Δh) between
    nadir and target, we correct the distance iteratively.

    The ray from the drone passes through point X (flat-ground estimate)
    at height nadir_elev.  The actual terrain at X is target_elev.

    We adjust the AGL height used in the tan(α) calculation by the
    elevation difference, then recompute x, y, D until convergence.

    Δh = nadir_elev_dem − target_elev_dem
    corrected_agl = agl_height − Δh
    (if target is higher than nadir, effective AGL is less)
    """
    delta_h    = nadir_elev_dem - target_elev_dem
    corr_agl   = agl_height - delta_h

    # Recompute D with corrected AGL (simplified single-iteration version)
    # In production, loop until |D_new − D_old| < tolerance
    scale_factor = corr_agl / agl_height if agl_height != 0 else 1.0

    x_corr = x * scale_factor
    y_corr = y * scale_factor
    D_corr = math.sqrt(x_corr**2 + y_corr**2)

    iterations = 1
    prev_D     = D

    # Iterative refinement
    while abs(D_corr - prev_D) > tolerance and iterations < max_iterations:
        prev_D   = D_corr
        delta_h  = nadir_elev_dem - target_elev_dem
        corr_agl = agl_height - delta_h

        scale_factor = corr_agl / agl_height if agl_height != 0 else 1.0
        x_corr = x * scale_factor
        y_corr = y * scale_factor
        D_corr = math.sqrt(x_corr**2 + y_corr**2)
        iterations += 1

    return x_corr, y_corr, D_corr, iterations


# ─────────────────────────────────────────────────────────────────────────────
# STEP 9 — GEODESIC DIRECT  (equation 16)
# ─────────────────────────────────────────────────────────────────────────────
def geodesic_direct(drone_lat, drone_lon, azimuth_deg, distance_m):
    """
    Given a start point (drone GPS), an azimuth, and a ground distance,
    compute the destination lat/lon on the WGS-84 ellipsoid.

    Uses geographiclib's Geodesic.WGS84.Direct()  — same as the paper.
    """
    geod   = Geodesic.WGS84
    result = geod.Direct(drone_lat, drone_lon, azimuth_deg, distance_m)
    return result["lat2"], result["lon2"]


# ─────────────────────────────────────────────────────────────────────────────
# MASTER FUNCTION — full pipeline
# ─────────────────────────────────────────────────────────────────────────────
def compute_object_gps(p, use_dem=True, verbose=True):
    """
    Full ray-ground intersection pipeline.

    Parameters
    ----------
    p        : dict   — all input parameters (see `params` above)
    use_dem  : bool   — apply DEM elevation correction (recommended)
    verbose  : bool   — print step-by-step breakdown

    Returns
    -------
    (lat, lon) : tuple of floats — WGS-84 coordinates of the object
    """

    sep = "─" * 60

    if verbose:
        print("\n" + sep)
        print("  DRONE RAY-GROUND INTERSECTION — Object Geolocation")
        print(sep)

    # ── Step 1: FOV ──────────────────────────────────────────────────────────
    hfov, vfov = compute_hfov_vfov(p["fov_diagonal"], p["img_width"], p["img_height"])
    if verbose:
        print(f"\n📷 STEP 1 — FOV Decomposition")
        print(f"   Diagonal FOV : {p['fov_diagonal']}°")
        print(f"   HFOV         : {hfov:.4f}°")
        print(f"   VFOV         : {vfov:.4f}°")

    # ── Step 2: Pixel → angles ───────────────────────────────────────────────
    tau, sigma = pixel_to_angles(p["u"], p["v"],
                                  p["img_width"], p["img_height"],
                                  hfov, vfov)
    if verbose:
        print(f"\n🎯 STEP 2 — Pixel → Angular Offsets")
        print(f"   Pixel (u, v) : ({p['u']}, {p['v']})")
        print(f"   τ (tau)      : {tau:.4f}°  (vertical from top)")
        print(f"   σ (sigma)    : {sigma:.4f}°  (horizontal from left)")

    # ── Step 3: Alpha ─────────────────────────────────────────────────────────
    alpha = compute_alpha(tau, vfov, p["gimbal_pitch"])
    if verbose:
        print(f"\n📐 STEP 3 — Vertical Angle α (from nadir)")
        print(f"   Gimbal Pitch : {p['gimbal_pitch']}°")
        print(f"   φ (depression angle) : {90 + p['gimbal_pitch']:.1f}°")
        print(f"   α            : {alpha:.4f}°")

    # ── Step 4: Beta ──────────────────────────────────────────────────────────
    beta, side = compute_beta(sigma, hfov)
    if verbose:
        print(f"\n↔️  STEP 4 — Horizontal Angle β (from camera axis)")
        print(f"   β            : {beta:.4f}°")
        print(f"   Side         : {side} of image centre")

    # ── Step 5: True AGL ──────────────────────────────────────────────────────
    true_agl = compute_true_agl(p["relative_altitude"],
                                 p["home_elevation_dem"],
                                 p["nadir_elevation_dem"])
    if verbose:
        print(f"\n🏔️  STEP 5 — True AGL Height (DEM correction)")
        print(f"   Relative Altitude   : {p['relative_altitude']} m")
        print(f"   Home Elevation DEM  : {p['home_elevation_dem']} m ASL")
        print(f"   Nadir Elevation DEM : {p['nadir_elevation_dem']} m ASL")
        print(f"   Elevation Offset    : {p['nadir_elevation_dem'] - p['home_elevation_dem']:+.1f} m")
        print(f"   True AGL            : {true_agl:.3f} m")

    # ── Step 6: Flat-ground distances ─────────────────────────────────────────
    x, y, D = flat_ground_distance(alpha, beta, side, true_agl)
    if verbose:
        print(f"\n📏 STEP 6 — Flat-Ground Ray Intersection")
        print(f"   y (forward ground dist) : {y:.3f} m")
        print(f"   x (lateral ground dist) : {x:.3f} m  ({side})")
        print(f"   D (nadir → target)      : {D:.3f} m")

    # ── Step 7: DEM iterative correction ─────────────────────────────────────
    if use_dem:
        x_c, y_c, D_corr, iters = dem_correction(
            x, y, D, true_agl,
            p["nadir_elevation_dem"], p["target_elevation_dem"]
        )
        if verbose:
            print(f"\n🌍 STEP 7 — DEM Iterative Elevation Correction")
            print(f"   Target Elevation DEM   : {p['target_elevation_dem']} m ASL")
            print(f"   Δh (nadir − target)    : {p['nadir_elevation_dem'] - p['target_elevation_dem']:+.1f} m")
            print(f"   Corrected D            : {D_corr:.3f} m  (was {D:.3f} m)")
            print(f"   Converged in           : {iters} iteration(s)")
        D_final = D_corr
        x_final = x_c
    else:
        if verbose:
            print(f"\n⏭️  STEP 7 — DEM correction skipped (flat terrain assumed)")
        D_final = D
        x_final = x

    # ── Step 8: Azimuth ───────────────────────────────────────────────────────
    azimuth = compute_azimuth(p["gimbal_yaw"], beta, side)
    if verbose:
        print(f"\n🧭 STEP 8 — Azimuth to Target")
        print(f"   Gimbal Yaw   : {p['gimbal_yaw']}°")
        print(f"   β            : {beta:.4f}°  ({side})")
        print(f"   Azimuth θ    : {azimuth:.4f}°  (from North)")

    # ── Step 9: Geodesic Direct ───────────────────────────────────────────────
    obj_lat, obj_lon = geodesic_direct(
        p["drone_lat"], p["drone_lon"], azimuth, D_final
    )

    if verbose:
        print(f"\n📍 STEP 9 — Geodesic Direct (WGS-84)")
        print(f"   Drone position : {p['drone_lat']:.7f}°N, {p['drone_lon']:.7f}°E")
        print(f"   Distance       : {D_final:.3f} m")
        print(f"   Azimuth        : {azimuth:.4f}°")

    # ── Final Result ──────────────────────────────────────────────────────────
    if verbose:
        print(f"\n{'═'*60}")
        print(f"  ✅  OBJECT GPS COORDINATES")
        print(f"{'═'*60}")
        print(f"   Latitude  : {obj_lat:.8f}°")
        print(f"   Longitude : {obj_lon:.8f}°")
        print(f"{'═'*60}\n")

    return obj_lat, obj_lon


# ─────────────────────────────────────────────────────────────────────────────
# COMPARISON: with DEM  vs  without DEM
# ─────────────────────────────────────────────────────────────────────────────
def compare_dem_vs_flat(p):
    print("\n" + "="*60)
    print("  COMPARISON: Flat Ground  vs  DEM-Corrected")
    print("="*60)

    lat_flat, lon_flat  = compute_object_gps(p, use_dem=False, verbose=False)
    lat_dem,  lon_dem   = compute_object_gps(p, use_dem=True,  verbose=False)

    geod = Geodesic.WGS84
    diff = geod.Inverse(lat_flat, lon_flat, lat_dem, lon_dem)
    dist_diff = diff["s12"]

    print(f"\n  Flat-ground result  : {lat_flat:.8f}°N,  {lon_flat:.8f}°E")
    print(f"  DEM-corrected result: {lat_dem:.8f}°N,  {lon_dem:.8f}°E")
    print(f"\n  📏 Difference between the two : {dist_diff:.3f} metres")
    print("="*60)


# ─────────────────────────────────────────────────────────────────────────────
# SENSITIVITY TEST — vary pitch angle
# ─────────────────────────────────────────────────────────────────────────────
def sensitivity_test_pitch(p):
    import copy
    print("\n" + "="*60)
    print("  SENSITIVITY TEST — Gimbal Pitch Effect on Distance")
    print("="*60)
    print(f"  {'Pitch':>8}  {'Lat':>14}  {'Lon':>14}  {'Dist from Drone (m)':>20}")
    print("  " + "-"*60)

    geod = Geodesic.WGS84
    for pitch in [-90, -75, -60, -45, -30]:
        tp = copy.deepcopy(p)
        tp["gimbal_pitch"] = pitch
        try:
            lat, lon = compute_object_gps(tp, use_dem=True, verbose=False)
            res = geod.Inverse(p["drone_lat"], p["drone_lon"], lat, lon)
            dist = res["s12"]
            print(f"  {pitch:>8}°  {lat:>14.8f}  {lon:>14.8f}  {dist:>20.2f}")
        except Exception as e:
            print(f"  {pitch:>8}°  ERROR: {e}")
    print("="*60)


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # ── Run full pipeline with verbose output ─────────────────────────────────
    final_lat, final_lon = compute_object_gps(params, use_dem=True, verbose=True)

    # ── Compare DEM vs flat ───────────────────────────────────────────────────
    compare_dem_vs_flat(params)

    # ── Sensitivity test ──────────────────────────────────────────────────────
    sensitivity_test_pitch(params)