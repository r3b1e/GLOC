"""Assemble a cross-fitted annual series from two site-adapted models (item 2, all years 2017-2025).

  python -m src.change_detection.crossfit --even_model M2_cs_selftrain --odd_model M2_cs_oddtrain \
      --out M2_cs_crossfit

M2 (even_model) was self-trained on pseudo-labels of the even years, so it is held out on the odd
years; the odd-trained twin (odd_model, same recipe) is held out on the even years. The series takes
every year from the model that never saw it:
  odd years  -> experiments/<even_model>/<year>
  even years -> experiments/<odd_model>/<year>
so all nine epochs are temporally held out. experiments/<out>/<year> are relative symlinks and
experiments/<out>/years.json declares the nine epochs, which change/patterns/plots/site_validation then
use instead of the config's analysis years. Each year's calibration comes from the model that mapped
it (summary.json "model"), so the "systematic" threshold term of change.py mixes two models here.
"""
from __future__ import annotations

import argparse
import json
import os

from src.common import SITE_EXP, get_logger

log = get_logger("crossfit")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--even_model", required=True, help="trained on even years -> used for odd years")
    ap.add_argument("--odd_model", required=True, help="trained on odd years -> used for even years")
    ap.add_argument("--out", required=True)
    ap.add_argument("--years", nargs="+", type=int, default=list(range(2017, 2026)))
    a = ap.parse_args()
    out = SITE_EXP / a.out
    out.mkdir(parents=True, exist_ok=True)
    source = {}
    for y in a.years:
        src_model = a.even_model if y % 2 else a.odd_model
        if not (SITE_EXP / src_model / str(y) / "mask.tif").exists():
            raise FileNotFoundError(f"{src_model} {y}: run src.inference.ensemble first")
        link = out / str(y)
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(os.path.join("..", src_model, str(y)), link)
        source[y] = src_model
    (out / "years.json").write_text(json.dumps(a.years))
    (out / "crossfit.json").write_text(json.dumps(dict(even_model=a.even_model, odd_model=a.odd_model,
                                                       source_by_year=source), indent=2))
    log.info("%s: %s", a.out, source)


if __name__ == "__main__":
    main()
