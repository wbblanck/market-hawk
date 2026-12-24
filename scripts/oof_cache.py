"""Reuse the out-of-fold predictions of the picks models between picks refreshes.

The picks refresh only needs the 2015-2024 walk-forward predictions of the two models it prices with (``ridge_v3`` for
spreads, ``xgb_v3`` for over/unders) to fit the outcome distributions (``price_slate.py`` reads only those rows). Those seasons never change (2025 is the locked
holdout and 2026 is never in them), so recomputing them twice a week is wasted work (a few minutes a model, about 14 minutes for the full ``run_walkforward.py``).

    python scripts/oof_cache.py --cache-dir /mnt/project-files/market-hawk/cache

Prints ``cache hit`` or ``cache miss`` and leaves ``data/processed/step3_oof_predictions.parquet`` ready for
``price_slate.py``. The cache file name carries a key made from the model code, the 2015-2024 rows of the nflverse
games and panels, the library versions, and the model id; if any of those change the key changes and the file is
rebuilt, so a stale cache cannot be picked up silently. ``--rebuild`` forces a rebuild; ``--key-only`` prints the key.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "data" / "processed" / "step3_oof_predictions.parquet"
LAST_SEASON = 2024
#: files whose content decides what the walk-forward predicts
CODE_GLOBS = ("src/nfl_market/models/*.py", "src/nfl_market/features/*.py", "src/nfl_market/data/games.py",
              "src/nfl_market/data/nflverse_ext.py", "src/nfl_market/data/weather.py", "src/nfl_market/holdout.py",
              "scripts/run_walkforward.py", "config/holdout/nfl_games_2025_v1.json")


def code_digest(root: Path = ROOT) -> str:
    h = hashlib.sha256()
    for pat in CODE_GLOBS:
        for f in sorted(root.glob(pat)):
            h.update(f.relative_to(root).as_posix().encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def frame_digest(df: pd.DataFrame) -> str:
    """Hash of the rows up to LAST_SEASON (a frame without season or game_id is hashed whole)."""
    if "season" in df.columns:
        df = df[df["season"].astype(int) <= LAST_SEASON]
    elif "game_id" in df.columns:
        df = df[df["game_id"].astype(str).str[:4].astype(int) <= LAST_SEASON]
    df = df.sort_index(axis=1)
    return hashlib.sha256(pd.util.hash_pandas_object(df.reset_index(drop=True), index=False).to_numpy().tobytes()
                          + ",".join(map(str, df.columns)).encode()).hexdigest()


def data_digest() -> str:
    from nfl_market.data.games import load_games
    from nfl_market.data.nflverse_ext import load_pace_panel, load_panels, load_weather_panel

    parts = [frame_digest(load_games())]
    for name, df in sorted(load_panels().items()):
        parts.append(name + frame_digest(df))
    for name, fn in (("weather", load_weather_panel), ("pace", load_pace_panel)):
        try:
            parts.append(name + frame_digest(fn()))
        except FileNotFoundError:
            parts.append(name + "missing")
    return hashlib.sha256("".join(parts).encode()).hexdigest()


def cache_key(model_id: str) -> str:
    import numpy
    import sklearn

    libs = f"pandas {pd.__version__} numpy {numpy.__version__} sklearn {sklearn.__version__}"
    if model_id.startswith("xgb"):
        import xgboost

        libs += f" xgboost {xgboost.__version__}"
    return hashlib.sha256(f"{model_id}|{code_digest()}|{data_digest()}|{libs}".encode()).hexdigest()[:16]


def cached_file(model_id: str, cache_dir: Path, rebuild: bool = False) -> Path:
    """The model's cache file for the current key, built first when missing."""
    key = cache_key(model_id)
    cache = cache_dir / f"oof_{model_id}_{key}.parquet"
    if cache.exists() and not rebuild:
        print(f"cache hit: {cache.name}")
        return cache
    print(f"cache miss: building {model_id} walk-forward {key} (a few minutes)")
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.parquet")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_walkforward.py"), "--models", model_id, "--oof-only",
                    "--out", str(tmp)], check=True)
    tmp.replace(cache)
    for old in cache.parent.glob(f"oof_{model_id}_*.parquet"):  # keep the folder to the current key only
        if old != cache:
            old.unlink()
    print(f"cache written: {cache}")
    return cache


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache-dir", default="/mnt/project-files/market-hawk/cache")
    ap.add_argument("--model", default="ridge_v3,xgb_v3", help="comma-separated model ids; each has its own cache file")
    ap.add_argument("--rebuild", action="store_true", help="ignore a cached file and rebuild it")
    ap.add_argument("--key-only", action="store_true")
    a = ap.parse_args(argv)
    models = [m for m in a.model.split(",") if m]
    if a.key_only:
        print("\n".join(cache_key(m) if len(models) == 1 else f"{m} {cache_key(m)}" for m in models))
        return 0
    files = [cached_file(m, Path(a.cache_dir), a.rebuild) for m in models]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if len(files) == 1:
        shutil.copyfile(files[0], OUT)
    else:
        pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).to_parquet(OUT, index=False)
    print(f"{' + '.join(models)} -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
