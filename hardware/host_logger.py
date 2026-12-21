#!/usr/bin/env python3
"""
host_logger.py — capture the HeatGuard/CPDM-HopKAN firmware serial stream to CSV.

Matches the firmware contract in heatguard_firmware_v2.ino:
    header line : t_ms,stream,v1,v2,v3,present
    boot line   : # boot ppg=.. temp=.. amb=.. acc=..   (skipped)
    data lines  : <millis>,<PPG|ACC|EDA|TMP>,<v1>,<v2>,<v3>,<0|1>

On exit it prints measured per-stream sample rates and a dropout count so you can verify
Milestone 2/3 of BENCH_TEST_PROTOCOL.md.

Usage:
    python host_logger.py --port COM5 --seconds 120 --out bench_log.csv
    python host_logger.py --port /dev/ttyUSB0 --seconds 120 --out bench_log.csv
    python host_logger.py --selftest        # no hardware; parse a synthetic stream

pyserial only for live capture:  pip install pyserial
"""
import argparse, sys, time, io

EXPECTED_HZ = {"PPG": 64, "ACC": 32, "EDA": 4, "TMP": 1}
HEADER = "t_ms,stream,v1,v2,v3,present"


def parse_stream(lines, out_fh=None):
    """Consume an iterable of text lines; return per-stream stats. Writes valid rows to out_fh."""
    counts = {}          # stream -> row count
    first_t = {}         # stream -> first t_ms seen
    last_t = {}          # stream -> last t_ms seen
    dropouts = {}        # stream -> count of present==0 rows
    n_bad = 0
    if out_fh:
        out_fh.write(HEADER + "\n")
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line == HEADER:
            continue
        parts = line.split(",")
        if len(parts) != 6:
            n_bad += 1
            continue
        try:
            t = int(parts[0])
            stream = parts[1]
            present = int(parts[5])
        except ValueError:
            n_bad += 1
            continue
        if stream not in EXPECTED_HZ:
            n_bad += 1
            continue
        counts[stream] = counts.get(stream, 0) + 1
        first_t.setdefault(stream, t)
        last_t[stream] = t
        if present == 0:
            dropouts[stream] = dropouts.get(stream, 0) + 1
        if out_fh:
            out_fh.write(line + "\n")

    stats = {}
    for s in EXPECTED_HZ:
        n = counts.get(s, 0)
        span_s = (last_t.get(s, 0) - first_t.get(s, 0)) / 1000.0
        hz = (n - 1) / span_s if span_s > 0 and n > 1 else 0.0
        stats[s] = {"rows": n, "hz": hz, "expected_hz": EXPECTED_HZ[s],
                    "dropouts": dropouts.get(s, 0)}
    stats["_bad_lines"] = n_bad
    return stats


def print_report(stats):
    print("\n stream  rows    Hz(meas)  Hz(exp)  dropouts")
    print(" ------  -----   --------  -------  --------")
    for s in EXPECTED_HZ:
        st = stats[s]
        flag = "" if st["rows"] == 0 else (" OK" if abs(st["hz"] - st["expected_hz"])
                                           <= 0.1 * st["expected_hz"] else " <-- off")
        print(f" {s:5}  {st['rows']:5d}   {st['hz']:7.2f}  {st['expected_hz']:7d}  "
              f"{st['dropouts']:8d}{flag}")
    print(f"\n bad/unparsed lines: {stats['_bad_lines']}")


def run_live(port, seconds, out_path):
    try:
        import serial  # pyserial
    except ImportError:
        sys.exit("pyserial not installed. Run: pip install pyserial")
    ser = serial.Serial(port, 115200, timeout=1)
    time.sleep(2)  # let the board reset
    deadline = time.time() + seconds

    def gen():
        while time.time() < deadline:
            raw = ser.readline().decode("utf-8", "replace")
            if raw:
                yield raw

    with open(out_path, "w", newline="") as fh:
        stats = parse_stream(gen(), out_fh=fh)
    ser.close()
    print(f"\n wrote {out_path}")
    print_report(stats)


def run_selftest():
    """Generate a synthetic 3-second stream at the target rates, incl. a 1 s EDA dropout."""
    lines = [HEADER, "# boot ppg=1 temp=1 amb=1 acc=1"]
    for ms in range(0, 3000):
        for s, hz in EXPECTED_HZ.items():
            period = 1000 // hz
            if ms % period == 0:
                present = 0 if (s == "EDA" and 1000 <= ms < 2000) else 1
                lines.append(f"{ms},{s},1.2345,6.789,0.0,{present}")
    stats = parse_stream(iter(lines), out_fh=io.StringIO())
    print_report(stats)
    # assertions: rates within tolerance and the injected 1 s EDA dropout (~4 rows) is caught
    ok = True
    for s, hz in EXPECTED_HZ.items():
        if abs(stats[s]["hz"] - hz) > 0.15 * hz:
            print(f" SELFTEST FAIL: {s} rate {stats[s]['hz']:.2f} != {hz}"); ok = False
    if stats["EDA"]["dropouts"] != 4:
        print(f" SELFTEST FAIL: expected 4 EDA dropouts, got {stats['EDA']['dropouts']}"); ok = False
    if stats["_bad_lines"] != 0:
        print(f" SELFTEST FAIL: {stats['_bad_lines']} bad lines"); ok = False
    print("\n SELFTEST PASS" if ok else "\n SELFTEST FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--seconds", type=int, default=120)
    ap.add_argument("--out", default="bench_log.csv")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(run_selftest())
    if not args.port:
        sys.exit("--port required for live capture (or use --selftest)")
    run_live(args.port, args.seconds, args.out)
