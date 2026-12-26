"""Run Quicklook's iterative TLS on the verified products in photometry.csv and cutouts.csv."""
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import astropy.units as u
import lightkurve as lk
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from quicklook.tql import TessQuickLook

ROOT = Path(__file__).resolve().parent


def lightcurve(path, host, tic):
    differential_sky = False
    if 'astrocut' in path.name:
        tpf = lk.TessTargetPixelFile(path, quality_bitmask="hard")
        coord = SkyCoord(float(host["RA_ICRS"]), float(host["DE_ICRS"]), unit="deg")
        x, y = tpf.wcs.world_to_pixel(coord)
        yy, xx = np.indices(tpf.shape[1:])
        radius = np.hypot(xx - x, yy - y)
        aperture = radius <= 1.5
        assert aperture.any() and radius.min() <= 0.72
        background = np.nanmedian(tpf.flux.value[:, radius >= 3], axis=1)
        lc = tpf.to_lightcurve(aperture_mask=aperture)
        net = lc.flux.value - background * aperture.sum()
        if np.nanmedian(net) <= 0:
            # In a crowded annulus, estimate sky from its faintest fixed pixels.
            median_image = np.nanmedian(tpf.flux.value, axis=0)
            sky = (radius >= 3) & (median_image <= np.nanpercentile(median_image[radius >= 3], 25))
            background = np.nanmedian(tpf.flux.value[:, sky], axis=1)
            net = lc.flux.value - background * aperture.sum()
        if np.nanmedian(net) <= 0:
            # Preserve the observed aperture baseline when crowding prevents an
            # absolute sky estimate. Only differential depths are interpretable.
            net = lc.flux.value - (background - np.nanmedian(background)) * aperture.sum()
            if np.nanmedian(net) <= 0:
                raise ValueError("No positive aperture flux")
            differential_sky = True
        lc.flux = net * lc.flux.unit
        pipeline = "tesscut_differential_sky" if differential_sky else "tesscut"
    else:
        lc = lk.read(path, quality_bitmask="hard")
        pipeline = str(lc.meta["AUTHOR"]).lower()
        assert int(lc.meta["TICID"]) == int(tic)
        if pipeline == "spoc":
            lc = lc.select_flux("pdcsap_flux")
    sector = int(lc.sector)
    lc = lc.remove_nans().normalize()
    if np.nanmedian(np.diff(lc.time.value)) * 86400 < 550:
        try:
            lc = lc.bin(time_bin_size=10 * u.minute).remove_nans()
        except ValueError as exc:
            if "read-only" not in str(exc):
                raise
            # Keep native cadences when Astropy cannot bin auxiliary columns.
            pass
    return pipeline, sector, lc


def run(row):
    host, product = row
    d = ROOT / host["source_id"]
    result = d / product.get("output", "signals.csv")
    if result.exists():
        return
    try:
        j = json.loads((d / "exofop.json").read_text())
        path = Path(product["fits_path"])
        pipeline, sector, lc = lightcurve(path, host, product["tic_id"])

        class LocalQuicklook(TessQuickLook):
            def get_lc(self, **kwargs):
                self.pipeline = pipeline
                self.sector = sector
                self.all_sectors = [sector]
                self.exptime = round(np.nanmedian(np.diff(lc.time.value)) * 86400)
                self.cadence = "long" if self.exptime >= 1800 else "short"
                return lc

            def get_simbad_obj_type(self):
                return None

        with patch("quicklook.tql.get_exofop_json", return_value=j):
            q = LocalQuicklook(host["host_name"], iterative_search=True, min_sde_iterative=7,
                               max_planets=3, tls_use_threads=1, verbose=False, show_plot=False,
                               neighbor_check=False, outdir=str(d), Porb_limits=(0.5, 13))
        frame = pd.DataFrame(q._summarize_iterative_candidates())
        if frame.empty:
            raise ValueError("No TLS result returned")
        frame["sector"] = sector
        frame["pipeline"] = pipeline
        frame["n_cadences"] = len(lc)
        frame["snr"] = [r.snr for r in q.iterative_tls_results]
        frame.to_csv(result, index=False)
        if result.name == "signals.csv":
            (d / "search_error.txt").unlink(missing_ok=True)
        print(host["source_id"], len(frame), flush=True)
    except Exception:
        import traceback
        (d / "search_error.txt").write_text(traceback.format_exc())


if __name__ == "__main__":
    hosts = {r["source_id"]: r for r in csv.DictReader((ROOT / "hosts.csv").open())}
    products = {}
    for name in ["photometry.csv", "cutouts.csv"]:
        if (ROOT / name).exists():
            for r in csv.DictReader((ROOT / name).open()):
                if r["fits_path"]:
                    products[r["source_id"]] = r
    tasks = [(hosts[k], v) for k, v in products.items()]
    with ProcessPoolExecutor(int(os.environ.get("WAKAI_WORKERS", "4"))) as pool:
        list(pool.map(run, tasks, chunksize=1))
