import argparse
import csv
import io
import re
import shutil
import zipfile
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

LEGACY_REQUIRED = {
    "INSTRUMENT", "SYMBOL", "EXPIRY_DT", "STRIKE_PR",
    "OPTION_TYP", "CLOSE", "SETTLE_PR", "CONTRACTS", "OPEN_INT", "TIMESTAMP",
}
UDIFF_REQUIRED = {
    "TradDt", "FinInstrmTp", "TckrSymb", "XpryDt", "StrkPric",
    "OptnTp", "ClsPric", "SttlmPric", "UndrlygPric", "TtlTradgVol", "OpnIntrst",
}


def parse_date_string(raw: str) -> Optional[date]:
    raw = raw.strip()
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%B-%Y", "%Y%m%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
    return None


def parse_date_from_filename(name: str) -> Optional[date]:
    # UDiFF: BhavCopy_NSE_FO_0_0_0_20240708_F_0000.csv.zip
    m = re.search(r"(\d{8})", name)
    if m:
        dt = parse_date_string(m.group(1))
        if dt and 2000 <= dt.year <= 2035:
            return dt
    # Legacy: fo05JUL2024bhav.csv.zip
    m = re.search(r"fo(\d{2}[A-Za-z]{3}\d{4})", name, re.IGNORECASE)
    if m:
        return parse_date_string(m.group(1).upper())
    # ISO: fo_2024-07-08.csv
    m = re.search(r"(\d{4}-\d{2}-\d{2})", name)
    if m:
        return parse_date_string(m.group(1))
    return None


def read_head(path: Path, n: int = 8192) -> bytes:
    """First n bytes of a file: all inspect_csv_header_and_date looks at."""
    with open(path, "rb") as fh:
        return fh.read(n)


def inspect_csv_header_and_date(csv_bytes: bytes) -> tuple[list[str], Optional[date]]:
    """Read only the header and first row to extract columns and internal trade date."""
    text = csv_bytes[:8192].decode("utf-8", errors="ignore")
    reader = csv.reader(io.StringIO(text))
    headers = [h.strip() for h in next(reader, [])]
    first_row = next(reader, [])
    if not headers or not first_row:
        return headers, None

    row_map = {h: first_row[i].strip() for i, h in enumerate(headers) if i < len(first_row)}
    raw_dt = row_map.get("TradDt") or row_map.get("TIMESTAMP")
    return headers, (parse_date_string(raw_dt) if raw_dt else None)


def organize_files(
    src_dir: Path,
    dest_dir: Path,
    month_fmt: str = "%m",
    overwrite: bool = False,
) -> dict[str, list]:
    """Unzip/copy all Bhavcopy files into dest_dir/YYYY/MM/fo_YYYY-MM-DD.csv."""
    src_resolved = src_dir.resolve()
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)

    stats: dict[str, list] = {
        "extracted": [],
        "skipped_cached": [],
        "corrupt": [],
        "date_mismatch": [],
        "duplicate_trade_date": [],
    }

    seen_dates: dict[date, Path] = {}

    # Collect all .zip and .csv files while excluding dest_dir itself
    candidates = sorted(
        p for p in src_resolved.rglob("*")
        if p.is_file()
        and dest_resolved not in p.parents
        and (p.suffix.lower() == ".zip" or p.suffix.lower() == ".csv")
    )

    print(f"Found {len(candidates)} candidate files in {src_resolved}")

    for path in candidates:
        file_dt = parse_date_from_filename(path.name)
        is_zip = path.suffix.lower() == ".zip"

        # Fast-path cache check if filename date already exists in dest_dir
        if file_dt and not overwrite:
            expected_out = (
                dest_resolved
                / f"{file_dt:%Y}"
                / file_dt.strftime(month_fmt)
                / f"fo_{file_dt:%Y-%m-%d}.csv"
            )
            if expected_out.exists() and expected_out.stat().st_size > 0:
                stats["skipped_cached"].append(str(path.name))
                seen_dates.setdefault(file_dt, expected_out)
                continue

        # Read raw CSV bytes (either from zip or directly from .csv)
        try:
            if is_zip:
                with zipfile.ZipFile(path, "r") as zf:
                    csv_members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                    if not csv_members:
                        stats["corrupt"].append((path.name, "No CSV inside zip"))
                        continue
                    csv_bytes = zf.read(csv_members[0])
            else:
                csv_bytes = path.read_bytes()
        except Exception as exc:
            stats["corrupt"].append((path.name, str(exc)))
            continue

        headers, internal_dt = inspect_csv_header_and_date(csv_bytes)
        if not headers or internal_dt is None:
            stats["corrupt"].append((path.name, "Empty or unreadable trade date"))
            continue

        # Catch NSE holiday-duplicate bug (filename says Day X, file contains Day X-1)
        if file_dt and internal_dt != file_dt:
            stats["date_mismatch"].append((path.name, str(file_dt), str(internal_dt)))

        # Place file according to true internal trade date
        out_folder = dest_resolved / f"{internal_dt:%Y}" / internal_dt.strftime(month_fmt)
        out_folder.mkdir(parents=True, exist_ok=True)
        out_path = out_folder / f"fo_{internal_dt:%Y-%m-%d}.csv"

        if internal_dt in seen_dates or (out_path.exists() and not overwrite):
            # Prefer UDiFF over Legacy if both exist for the same 2024 overlap date
            if "TckrSymb" in headers and out_path.exists():
                existing_headers, _ = inspect_csv_header_and_date(read_head(out_path))
                if "TckrSymb" not in existing_headers:
                    out_path.write_bytes(csv_bytes)
                    stats["extracted"].append(str(out_path))
                    seen_dates[internal_dt] = out_path
                    continue
            stats["duplicate_trade_date"].append((path.name, str(internal_dt)))
            continue

        if is_zip:
            out_path.write_bytes(csv_bytes)
        else:
            shutil.copy2(path, out_path)

        seen_dates[internal_dt] = out_path
        stats["extracted"].append(str(out_path))

    return stats


def verify_organized_dataset(dest_dir: Path, symbol: str = "NIFTY", deep_sample: int = 25) -> None:
    """Audit completeness, schemas, gaps, and option-pricing sanity."""
    csv_files = sorted(dest_dir.rglob("fo_*.csv"))
    print("\n" + "=" * 65)
    print(f"VERIFICATION REPORT — {dest_dir.resolve()}")
    print("=" * 65)
    print(f"Total organized daily CSVs: {len(csv_files)}")

    if not csv_files:
        print("[FAIL] No organized CSV files found.")
        return

    dates_by_year: dict[int, list[date]] = defaultdict(list)
    schema_errors: list[tuple[str, str]] = []
    udiff_count = 0
    legacy_count = 0
    all_dates: list[date] = []

    for f in csv_files:
        dt = parse_date_from_filename(f.name)
        headers, internal_dt = inspect_csv_header_and_date(read_head(f))
        hset = set(headers)

        if UDIFF_REQUIRED.issubset(hset):
            udiff_count += 1
        elif LEGACY_REQUIRED.issubset(hset):
            legacy_count += 1
        else:
            schema_errors.append((str(f.relative_to(dest_dir)), "Missing required columns"))

        if internal_dt is None or (dt and internal_dt != dt):
            schema_errors.append((str(f.relative_to(dest_dir)), f"Date mismatch: {dt} vs {internal_dt}"))

        if internal_dt:
            dates_by_year[internal_dt.year].append(internal_dt)
            all_dates.append(internal_dt)

    all_dates.sort()
    print(f"Format breakdown: {legacy_count} Legacy | {udiff_count} UDiFF")

    # 1. Trading day count per year (NSE typically has 246–252 trading days/year)
    print("\n1. Trading Days Per Year (Expect ~246–252 for full years):")
    for yr in sorted(dates_by_year):
        ds = sorted(dates_by_year[yr])
        flag = "OK" if (245 <= len(ds) <= 254 or yr == date.today().year) else "CHECK"
        print(f"   {yr}: {len(ds):3d} days  ({ds[0]} -> {ds[-1]})  [{flag}]")

    # 2. Suspicious weekday gaps (>3 consecutive missing weekdays)
    print("\n2. Suspicious Gaps (>3 consecutive missing weekdays):")
    gaps = []
    for prev_d, next_d in zip(all_dates, all_dates[1:]):
        missing_wd = 0
        cur = prev_d + timedelta(days=1)
        while cur < next_d:
            if cur.weekday() < 5:
                missing_wd += 1
            cur += timedelta(days=1)
        if missing_wd >= 4:
            gaps.append((prev_d, next_d, missing_wd))

    if not gaps:
        print("   [PASS] No suspicious multi-day weekday gaps detected.")
    else:
        for prev_d, next_d, n in gaps:
            print(f"   [WARN] Gap of {n} weekdays between {prev_d} and {next_d}")

    # 3. Schema check
    print("\n3. Schema & Date Integrity:")
    if not schema_errors:
        print("   [PASS] All files match Legacy or UDiFF schemas with valid dates.")
    else:
        print(f"   [FAIL] {len(schema_errors)} file issues found (showing first 10):")
        for fname, reason in schema_errors[:10]:
            print(f"          - {fname}: {reason}")

    # 4. Deep content & no-arbitrage sanity check across evenly spaced sample files
    step = max(1, len(csv_files) // deep_sample)
    sample_files = csv_files[::step]
    bad_samples = []
    parity_checks = []

    for f in sample_files:
        df = pd.read_csv(f, dtype=str, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        is_udiff = "TckrSymb" in df.columns

        if is_udiff:
            sym_col, inst_col, opt_col = "TckrSymb", "FinInstrmTp", "OptnTp"
            k_col, p_col, s_col, exp_col = "StrkPric", "ClsPric", "UndrlygPric", "XpryDt"
            opt_vals = {"IDO", "STO"}
        else:
            sym_col, inst_col, opt_col = "SYMBOL", "INSTRUMENT", "OPTION_TYP"
            k_col, p_col, s_col, exp_col = "STRIKE_PR", "CLOSE", None, "EXPIRY_DT"
            opt_vals = {"OPTIDX", "OPTSTK"}

        df[sym_col] = df[sym_col].str.strip()
        df[inst_col] = df[inst_col].str.strip()
        df[opt_col] = df[opt_col].str.strip()

        sub = df[(df[sym_col] == symbol) & (df[inst_col].isin(opt_vals))].copy()
        if sub.empty:
            bad_samples.append((f.name, f"Zero {symbol} option rows"))
            continue

        strikes = pd.to_numeric(sub[k_col], errors="coerce")
        prices = pd.to_numeric(sub[p_col], errors="coerce")
        types = set(sub[opt_col].dropna().unique())

        if strikes.isna().any() or (strikes <= 0).any():
            bad_samples.append((f.name, "Invalid or non-positive strikes"))
        if prices.isna().any() or (prices < 0).any():
            bad_samples.append((f.name, "Negative or NaN close prices"))
        if not {"CE", "PE"}.issubset(types):
            bad_samples.append((f.name, f"Missing CE or PE (found {types})"))

        # Quick ATM Put-Call Parity check on UDiFF files (where spot is known)
        if is_udiff and s_col in sub.columns:
            sub["_K"] = strikes
            sub["_P"] = prices
            sub["_S"] = pd.to_numeric(sub[s_col], errors="coerce")
            spot = sub["_S"].dropna().median()
            nearest_exp = sorted(sub[exp_col].dropna().unique())[0]
            exp_df = sub[sub[exp_col] == nearest_exp]
            atm_k = exp_df.iloc[(exp_df["_K"] - spot).abs().argsort()[:1]]["_K"].values[0]
            ce = exp_df[(exp_df["_K"] == atm_k) & (exp_df[opt_col] == "CE")]["_P"]
            pe = exp_df[(exp_df["_K"] == atm_k) & (exp_df[opt_col] == "PE")]["_P"]
            if not ce.empty and not pe.empty:
                # Implied forward F ≈ K + (C - P); should sit close to spot (within ~2%)
                implied_f = atm_k + (ce.values[0] - pe.values[0])
                rel_diff = abs(implied_f - spot) / spot
                parity_checks.append((f.name, spot, implied_f, rel_diff))

    print(f"\n4. Deep Content Check ({len(sample_files)} sampled files for {symbol}):")
    if not bad_samples:
        print(f"   [PASS] All sampled files have valid {symbol} CE/PE rows, strikes, and prices.")
    else:
        for fname, err in bad_samples:
            print(f"   [FAIL] {fname}: {err}")

    if parity_checks:
        worst = max(parity_checks, key=lambda x: x[3])
        status = "PASS" if worst[3] < 0.03 else "WARN"
        print(
            f"   [{status}] Put-Call Parity sanity ({len(parity_checks)} UDiFF samples): "
            f"max |F - S|/S = {worst[3]*100:.2f}% on {worst[0]} (S={worst[1]:.1f}, F≈{worst[2]:.1f})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unzip NSE Bhavcopy archives into year/month folders and verify data."
    )
    parser.add_argument(
        "--src",
        type=Path,
        default=Path.cwd() / "download_nse",
        help="Folder containing downloaded .csv.zip / .csv files (default: ./download_nse)",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path.cwd() / "organized_nse",
        help="Output folder structured as YYYY/MM/ (default: ./organized_nse)",
    )
    parser.add_argument(
        "--month-format",
        choices=["number", "name"],
        default="number",
        help="Subfolder format: 'number' -> 2024/07 (default) or 'name' -> 2024/Jul",
    )
    parser.add_argument("--symbol", default="NIFTY", help="Symbol to verify (default: NIFTY)")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract existing files")
    args = parser.parse_args()

    mfmt = "%m" if args.month_format == "number" else "%b"
    stats = organize_files(args.src, args.dest, month_fmt=mfmt, overwrite=args.overwrite)

    print("\nExtraction Summary:")
    print(f"  Extracted new:        {len(stats['extracted'])}")
    print(f"  Skipped (cached):     {len(stats['skipped_cached'])}")
    print(f"  Holiday/date fixes:   {len(stats['date_mismatch'])}")
    print(f"  Duplicate trade days: {len(stats['duplicate_trade_date'])}")
    print(f"  Corrupt/unreadable:   {len(stats['corrupt'])}")
    if stats["corrupt"]:
        for item in stats["corrupt"][:10]:
            print(f"    [CORRUPT] {item}")

    verify_organized_dataset(args.dest, symbol=args.symbol)


if __name__ == "__main__":
    main()