import argparse
import csv
import io
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

# NSE switched F&O Bhavcopy to UDiFF in mid-2024; overlap existed Jan–Jul 2024
UDIFF_CUTOFF = date(2024, 7, 8)
UDIFF_OVERLAP_START = date(2024, 1, 1)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/all-reports-derivatives",
}


def build_urls(d: date) -> list[str]:
    """Return candidate NSE archive URLs in priority order for date d."""
    udiff = (
        f"https://nsearchives.nseindia.com/content/fo/"
        f"BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    )
    mon = d.strftime("%b").upper()
    legacy = (
        f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/"
        f"{d:%Y}/{mon}/fo{d:%d}{mon}{d:%Y}bhav.csv.zip"
    )

    if d >= UDIFF_CUTOFF:
        return [udiff]
    if d >= UDIFF_OVERLAP_START:
        # Try UDiFF first (includes underlying spot price), fall back to Legacy
        return [udiff, legacy]
    return [legacy]


def extract_internal_trade_date(csv_bytes: bytes) -> Optional[date]:
    """Read the actual trade date inside the CSV to detect holiday duplicates."""
    text = csv_bytes.decode("utf-8", errors="ignore")
    reader = csv.reader(io.StringIO(text))
    try:
        headers = [h.strip() for h in next(reader)]
        first_row = next(reader)
    except StopIteration:
        return None

    row_map = {h: first_row[i].strip() for i, h in enumerate(headers) if i < len(first_row)}

    raw_dt = row_map.get("TradDt") or row_map.get("TIMESTAMP")
    if not raw_dt:
        return None

    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%B-%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(raw_dt, fmt).date()
        except ValueError:
            continue
    return None


def load_holiday_cache(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def append_holiday_cache(path: Path, d: date) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{d.isoformat()}\n")


def download_range(start: date, end: date, out_dir: Path, delay: float) -> list[Path]:
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    holiday_cache_file = out_dir / "holidays_cache.txt"
    holidays = load_holiday_cache(holiday_cache_file)

    session = requests.Session()
    session.headers.update(HEADERS)

    saved_files: list[Path] = []
    curr = start

    while curr <= end:
        iso = curr.isoformat()
        out_csv = raw_dir / f"fo_{iso}.csv"

        # 1. Skip weekends
        if curr.weekday() >= 5:
            curr += timedelta(days=1)
            continue

        # 2. Local cache hit: already downloaded
        if out_csv.exists() and out_csv.stat().st_size > 0:
            print(f"[CACHE]   {iso}")
            saved_files.append(out_csv)
            curr += timedelta(days=1)
            continue

        # 3. Local cache hit: previously confirmed holiday / non-trading day
        if iso in holidays:
            print(f"[HOLIDAY] {iso} (cached)")
            curr += timedelta(days=1)
            continue

        # 4. Fetch from NSE archives
        downloaded = False
        got_404_all = True

        for url in build_urls(curr):
            try:
                resp = session.get(url, timeout=25)
                if resp.status_code == 200:
                    got_404_all = False
                    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                        csv_name = zf.namelist()[0]
                        csv_bytes = zf.read(csv_name)

                    internal_dt = extract_internal_trade_date(csv_bytes)
                    if internal_dt is not None and internal_dt != curr:
                        print(f"[HOLIDAY] {iso} (NSE returned {internal_dt} file, skipping)")
                        append_holiday_cache(holiday_cache_file, curr)
                        holidays.add(iso)
                        downloaded = False
                        break

                    out_csv.write_bytes(csv_bytes)
                    saved_files.append(out_csv)
                    print(f"[OK]      {iso} <- {url.rsplit('/', 1)[-1]}")
                    downloaded = True
                    break

                elif resp.status_code == 404:
                    continue
                else:
                    got_404_all = False
                    print(f"[WARN {resp.status_code}] {iso} — backing off 15s")
                    time.sleep(15)
            except Exception as exc:
                got_404_all = False
                print(f"[ERR]     {iso}: {exc}")

        if not downloaded and got_404_all:
            print(f"[404]     {iso} (holiday/missing, cached)")
            append_holiday_cache(holiday_cache_file, curr)
            holidays.add(iso)

        time.sleep(delay)
        curr += timedelta(days=1)

    return saved_files


def normalize_single_csv(csv_path: Path, symbol_filter: Optional[str]) -> pd.DataFrame:
    """Normalize either UDiFF or Legacy F&O Bhavcopy into a unified options DataFrame."""
    df = pd.read_csv(csv_path, dtype=str, low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    # Strip whitespace from string cells
    for col in df.columns:
        df[col] = df[col].str.strip()

    is_udiff = "TckrSymb" in df.columns

    if is_udiff:
        df = df[df["FinInstrmTp"].isin(["IDO", "STO"])].copy()
        if symbol_filter:
            df = df[df["TckrSymb"] == symbol_filter]
        if df.empty:
            return pd.DataFrame()

        out = pd.DataFrame({
            "trade_date": pd.to_datetime(df["TradDt"], errors="coerce"),
            "symbol": df["TckrSymb"],
            "instrument_type": df["FinInstrmTp"],
            "expiry_date": pd.to_datetime(df["XpryDt"], errors="coerce"),
            "strike": pd.to_numeric(df["StrkPric"], errors="coerce"),
            "option_type": df["OptnTp"],
            "open": pd.to_numeric(df["OpnPric"], errors="coerce"),
            "high": pd.to_numeric(df["HghPric"], errors="coerce"),
            "low": pd.to_numeric(df["LwPric"], errors="coerce"),
            "close": pd.to_numeric(df["ClsPric"], errors="coerce"),
            "settle_price": pd.to_numeric(df["SttlmPric"], errors="coerce"),
            "spot_price": pd.to_numeric(df["UndrlygPric"], errors="coerce"),
            "volume": pd.to_numeric(df["TtlTradgVol"], errors="coerce"),
            "open_interest": pd.to_numeric(df["OpnIntrst"], errors="coerce"),
        })
    else:
        df = df[df["INSTRUMENT"].isin(["OPTIDX", "OPTSTK"])].copy()
        if symbol_filter:
            df = df[df["SYMBOL"] == symbol_filter]
        if df.empty:
            return pd.DataFrame()

        out = pd.DataFrame({
            "trade_date": pd.to_datetime(df["TIMESTAMP"], errors="coerce"),
            "symbol": df["SYMBOL"],
            "instrument_type": df["INSTRUMENT"],
            "expiry_date": pd.to_datetime(df["EXPIRY_DT"], errors="coerce"),
            "strike": pd.to_numeric(df["STRIKE_PR"], errors="coerce"),
            "option_type": df["OPTION_TYP"],
            "open": pd.to_numeric(df["OPEN"], errors="coerce"),
            "high": pd.to_numeric(df["HIGH"], errors="coerce"),
            "low": pd.to_numeric(df["LOW"], errors="coerce"),
            "close": pd.to_numeric(df["CLOSE"], errors="coerce"),
            "settle_price": pd.to_numeric(df["SETTLE_PR"], errors="coerce"),
            "spot_price": float("nan"),  # Legacy Bhavcopy has no spot column
            "volume": pd.to_numeric(df["CONTRACTS"], errors="coerce"),
            "open_interest": pd.to_numeric(df["OPEN_INT"], errors="coerce"),
        })

    out["dte"] = (out["expiry_date"] - out["trade_date"]).dt.days
    out["T"] = out["dte"] / 365.0
    out = out.dropna(subset=["trade_date", "expiry_date", "strike"])
    out = out[out["dte"] > 0]
    return out


def merge_files(files: list[Path], out_dir: Path, start: date, end: date, symbol: str) -> Path:
    sym_filter = None if symbol.upper() == "ALL" else symbol.upper()
    frames = []
    for f in sorted(files):
        part = normalize_single_csv(f, sym_filter)
        if not part.empty:
            frames.append(part)

    if not frames:
        raise RuntimeError("No matching options rows found in the downloaded range.")

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(
        subset=["trade_date", "symbol", "expiry_date", "strike", "option_type"]
    )
    merged = merged.sort_values(["trade_date", "expiry_date", "strike", "option_type"])

    out_path = out_dir / f"nse_options_{symbol.upper()}_{start:%Y%m%d}_{end:%Y%m%d}.csv"
    merged.to_csv(out_path, index=False)
    print(f"\n[MERGED] Saved {len(merged):,} rows -> {out_path}")
    return out_path


def parse_args() -> argparse.Namespace:
    default_dir = Path.cwd() / "download_nse"
    parser = argparse.ArgumentParser(
        description="Download, cache, and merge NSE F&O Bhavcopy options data."
    )
    parser.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_dir,
        help=f"Download/cache directory (default: {default_dir})",
    )
    parser.add_argument(
        "--symbol",
        default="NIFTY",
        help="Underlying ticker to keep (e.g. NIFTY, BANKNIFTY, or ALL). Default: NIFTY",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.5,
        help="Seconds to sleep between live requests (default: 2.5)",
    )
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="Only download raw CSVs into cache without building the merged CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    if start > end:
        raise ValueError("--start must be on or before --end")

    print(f"Cache directory: {args.out_dir.resolve()}")
    files = download_range(start, end, args.out_dir, args.delay)

    if not args.no_merge and files:
        merge_files(files, args.out_dir, start, end, args.symbol)


if __name__ == "__main__":
    main()