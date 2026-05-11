# Object Geolocation from Drone Imagery

Compute the WGS-84 latitude/longitude of an object detected in a drone image
by ray-casting the camera ray to the ground and (optionally) refining against
a Digital Elevation Model (DEM).

Based on:
> Sambolek & Ivasic-Kos, *"Determining the geolocation of a person detected in
> an image taken with a drone"*, CVIU (2023).

## Pipeline

1. Compute HFOV / VFOV from the diagonal FOV and image aspect ratio.
2. Convert pixel `(u, v)` to angular offsets `(τ, σ)`.
3. Compute the vertical angle `α` (from nadir) and horizontal angle `β`.
4. Flat-ground intersection → ground `(x, y)` offsets in metres.
5. DEM correction → iteratively adjust for terrain elevation.
6. Azimuth + geodesic `Direct()` → final WGS-84 lat / lon.

## Files

- `drone_geolocation.py` — main pipeline (synthetic example inputs at the top).
- `test_geoloction.py` — tests / experiments.

## Requirements

- Python 3.9+
- [`geographiclib`](https://pypi.org/project/geographiclib/)

Install:

```bash
python -m venv .venv
source .venv/bin/activate
pip install geographiclib
```

## Usage

Edit the `params` dictionary at the top of `drone_geolocation.py` with your
drone's GPS, altitude, gimbal orientation, camera intrinsics, and the pixel
location of the detected object, then run:

```bash
python drone_geolocation.py
```

The script prints the estimated ground (lat, lon) of the detected object.
