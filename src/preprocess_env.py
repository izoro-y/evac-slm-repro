"""Preprocess public evacuation orders, NHC wind speed forecasts, and traffic series."""
import hashlib
import json
import re

import numpy as np
import pandas as pd

from .paths import PROCESSED_DIR, RAW_DIR

START_DATE = pd.Timestamp("2017-09-03")
ANCHOR_UTC_LOCAL = pd.Timestamp("2017-09-10 09:00")
HORIZONS = (12, 24, 36, 48, 72, 96, 120)

STATIONS = {
    "Duval": "JACKSONVILLE", "Alachua": "GAINESVILLE FL", "Volusia": "DAYTONA BEACH",
    "Sumter": "THE VILLAGES", "Orange": "ORLANDO FL", "Brevard": "COCOA BEACH FL",
    "St. Lucie": "FT PIERCE FL", "Palm Beach": "W PALM BEACH", "Broward": "FT LAUDERDALE",
    "Miami-Dade": "MIAMI FL", "Monroe": "KEY WEST FL", "Collier": "NAPLES FL",
    "Lee": "FT MYERS FL", "Sarasota": "VENICE FL", "Hillsborough": "TAMPA FL",
    "Levy": "CEDAR KEY FL", "Leon": "TALLAHASSEE FL", "Wakulla": "ST MARKS FL",
    "Franklin": "APALACHICOLA", "Bay": "PANAMA CITY FL", "Santa Rosa": "WHITING FLD FL",
    "Escambia": "PENSACOLA FL",
}
PROXIES = {
    "Pinellas": "TAMPA FL", "Charlotte": "VENICE FL", "St. Johns": "JACKSONVILLE",
    "Okeechobee": "FT PIERCE FL", "Indian River": "FT PIERCE FL", "Martin": "FT PIERCE FL",
    "Highlands": "FT MYERS FL", "Glades": "FT MYERS FL", "Polk": "TAMPA FL",
    "Manatee": "VENICE FL", "Pasco": "TAMPA FL", "Osceola": "ORLANDO FL", "Seminole": "ORLANDO FL",
    "Lake": "THE VILLAGES", "Marion": "THE VILLAGES", "Hendry": "FT MYERS FL",
    "Nassau": "JACKSONVILLE", "Flagler": "DAYTONA BEACH", "Hernando": "TAMPA FL",
    "Citrus": "CEDAR KEY FL", "Clay": "JACKSONVILLE", "Putnam": "GAINESVILLE FL",
}
EXTRA_STATIONS = ["MAYPORT NS FL", "PATRICK AFB", "HOMESTEAD ARB", "MARATHON FL"]
CDT_STATIONS = {"PANAMA CITY FL", "WHITING FLD FL", "PENSACOLA FL"}
ALL_STATION_NAMES = sorted(set(STATIONS.values()) | set(EXTRA_STATIONS))
NHC_URL = "https://www.nhc.noaa.gov/archive/2017/al11/al112017.wndprb.{:03d}.shtml"

KEYS_STATIONS = {900164: "N"}
TAMPA_STATIONS = {
    140190: "N", 140199: "N", 100106: "E", 100080: "E",
    100162: "E", 150183: "S", 109953: "S", 100373: "S",
}


def build_evacuation_orders():
    """Extract Florida evacuation announcements and zone schedules from HEvOD."""
    source = RAW_DIR / "hevod" / "HEvOD_2014-2022.csv"
    all_orders = pd.read_csv(source, sep="|")
    fl = all_orders.loc[
        (all_orders.State == "FL")
        & all_orders["Event Name"].isin(["Hurricane Irma", "Hurricane Ian"])
        & all_orders["Order Type Code"].isin([1, 2, 3])
    ].copy()
    fl["County FIPS"] = fl["County FIPS"].astype("Int64")
    for field in ["Announcement", "Effective"]:
        fl[field] = pd.to_datetime(fl[field + " Date"] + " " + fl[field + " Time"])
    fl["effective_before_announcement"] = fl.Effective < fl.Announcement
    fl["clock_unknown"] = fl.Announcement.isna() | fl["Time Zone"].isna()
    fl.to_csv(PROCESSED_DIR / "orders_audit.csv", index=False, encoding="utf-8-sig")

    irma = fl.loc[(fl.Year == 2017) & fl["County FIPS"].isin([12087, 12057, 12103])]
    assert len(irma) == 5 and (irma["Order Type Code"] == 1).all()
    rows = []
    zone_specs = [
        ("Keys", "Monroe_resident", 12087, "All residents"),
        ("Tampa", "Hillsborough_A", 12057, "Zone A"),
        ("Tampa", "Pinellas_A", 12103, "Zone A, mobile homes"),
        ("Tampa", "Pinellas_B", 12103, "Residents & businesses in Zone B."),
    ]
    for region, zone, fips, area in zone_specs:
        matching = irma[(irma["County FIPS"] == fips) & irma["Evacuation Area"].str.startswith(area)]
        assert len(matching) == 1
        order = matching.iloc[0]
        for t, date in enumerate(pd.date_range(START_DATE, periods=14)):
            public = order.Announcement <= date
            lag = (date - order.Announcement.normalize()).days if public else None
            effective = (int(order.Effective <= date) if pd.notna(order.Effective) else None) if public else 0
            rows.append(
                dict(
                    region=region,
                    zone=zone,
                    county=order.County.removesuffix(" County"),
                    date=date.date().isoformat(),
                    t=t,
                    mandatory=int(public),
                    voluntary=0,
                    days=lag,
                    effective=effective,
                    fips=fips,
                )
            )
    frame = pd.DataFrame(rows).astype({"days": "Int64", "effective": "Int64"})
    frame.to_csv(PROCESSED_DIR / "orders_daily.csv", index=False, encoding="utf-8-sig")

    targets = []
    for region, start_h, peak_h, detectors in [("Keys", 120, 89, 1), ("Tampa", 47, 21, 9)]:
        onset = ANCHOR_UTC_LOCAL - pd.Timedelta(hours=start_h)
        peak = ANCHOR_UTC_LOCAL - pd.Timedelta(hours=peak_h)
        targets.append(
            dict(
                region=region,
                detectors=detectors,
                start_lead_h=start_h,
                peak_lead_h=peak_h,
                anchor=ANCHOR_UTC_LOCAL,
                start_derived=onset,
                peak_derived=peak,
                start_t=(onset - START_DATE).days,
                peak_t=(peak - START_DATE).days,
                source="USDOT_report_Table1_pp25-26",
            )
        )
    pd.DataFrame(targets).to_csv(PROCESSED_DIR / "report_targets.csv", index=False, encoding="utf-8-sig")


def _parse_nhc_bulletin(bulletin_id: int):
    path = RAW_DIR / "nhc_bulletins" / f"{bulletin_id:03d}.html"
    text = path.read_text(encoding="utf-8")
    assert int(re.search(r"WIND SPEED PROBABILITIES NUMBER\s+(\d+)", text)[1]) == bulletin_id
    hour, day = re.search(r"(\d\d)00 UTC [A-Z]{3} SEP (\d+) 2017", text).groups()
    stamp = pd.Timestamp(2017, 9, int(day), int(hour))
    cycle = int(re.search(r"(\d\d)Z [A-Z]{3} AND THE FORECAST HOUR", text)[1])
    start = stamp - pd.Timedelta(hours=(stamp.hour - cycle) % 24)

    result = {}
    for line in text.splitlines():
        m = re.match(r"^(.{1,14}?)\s+(34|50|64)\s+([X0-9]+)\s+(.+)$", line.strip())
        if m is None or m[1] not in ALL_STATION_NAMES:
            continue
        pairs = re.findall(r"([X0-9]+)\(\s*([X0-9]+)\)", m[4])
        assert len(pairs) == 6
        result[m[1], m[2]] = [(m[3], m[3])] + pairs

    info = dict(
        bulletin=bulletin_id,
        issue_utc=stamp,
        cycle_utc=start,
        url=NHC_URL.format(bulletin_id),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    return info, result


def build_wind_forecasts():
    """Align archived NHC wind speed probability bulletins to six-hour local decision times."""
    data = []
    for i in range(11, 53):
        info, records = _parse_nhc_bulletin(i)
        for station in ALL_STATION_NAMES:
            row = dict(station=station, bulletin=i, issue_utc=info["issue_utc"], cycle_utc=info["cycle_utc"])
            for k in ["34", "50", "64"]:
                key = (station, k)
                row["listed" + k] = int(key in records)
                cp = []
                for h, (op, cum) in zip(HORIZONS, records.get(key, [("X", "X")] * len(HORIZONS))):
                    row[f"p{k}_{h}"] = 0 if cum == "X" else int(cum) / 100
                    row[f"op{k}_{h}"] = 0 if op == "X" else int(op) / 100
                    cp.append(row[f"p{k}_{h}"])
                row["p" + k] = cp[-1]
                hit = next((h for h, p in zip(HORIZONS, cp) if p >= 0.10), None)
                row[f"first10_{k}_utc"] = info["cycle_utc"] + pd.Timedelta(hours=hit) if hit else pd.NaT
            data.append(row)
    raw = pd.DataFrame(data)

    grid = []
    for station, s in raw.groupby("station"):
        offset = 5 if station in CDT_STATIONS else 4
        local = pd.date_range(START_DATE, periods=14 * 4, freq="6h")
        times = pd.DataFrame(
            dict(
                date=local.date,
                t=(local - START_DATE).days,
                hour=local.hour,
                decision_utc=local + pd.Timedelta(hours=offset),
            )
        )
        f = pd.merge_asof(
            times,
            s.sort_values("issue_utc"),
            left_on="decision_utc",
            right_on="issue_utc",
            direction="backward",
            tolerance=pd.Timedelta(hours=6),
        )
        f["station"] = station
        f["age_h"] = (f.decision_utc - f.issue_utc).dt.total_seconds() / 3600
        f["available"] = f.issue_utc.notna().astype(int)
        f["tz"] = "CDT" if offset == 5 else "EDT"
        for k in ["34", "50", "64"]:
            f[f"eta{k}_h"] = (f[f"first10_{k}_utc"] - f.decision_utc).dt.total_seconds() / 3600
        grid.append(f)
    grid = pd.concat(grid, ignore_index=True)

    sites = pd.DataFrame([dict(county=c, station=s, proxy=int(c in PROXIES)) for c, s in (STATIONS | PROXIES).items()])
    f = sites.merge(grid, on="station").sort_values(["county", "t", "hour"])
    assert f.groupby("county").size().eq(56).all()
    f.to_csv(PROCESSED_DIR / "county_wind_6h.csv", index=False)


def build_tmas_event_traffic():
    """Verify TMAS station archives and compute event-window net outbound passages."""
    traffic_dir = RAW_DIR / "traffic"
    for item in pd.read_csv(traffic_dir / "checksums.csv").itertuples():
        blob = (traffic_dir / item.name).read_bytes()
        assert len(blob) == item.bytes and hashlib.sha256(blob).hexdigest() == item.sha256

    def load_tmas(name):
        s = pd.read_csv(traffic_dir / f"{name}.csv.gz")
        s["stamp"] = pd.to_datetime(
            dict(year=s.year + 2000, month=s.month, day=s.day, hour=s.hours.str[:2].astype(int))
        )
        s["DIR"] = s.direction.map({1: "N", 3: "E", 5: "S", 7: "W"})
        return s.groupby(["station_id", "DIR", "stamp"]).veh_count.sum().sort_index()

    event_hours = pd.date_range(START_DATE, periods=8 * 24, freq="h")
    flow = pd.concat([load_tmas("tampa"), load_tmas("keys")])
    rows = []
    for region, mapping in [("Keys", KEYS_STATIONS), ("Tampa", TAMPA_STATIONS)]:
        inbound_map = {"N": "S", "S": "N", "E": "W"}
        series = sum(
            pd.DataFrame(
                {
                    "outbound": flow.loc[site].unstack("DIR").reindex(event_hours)[out],
                    "inbound": flow.loc[site].unstack("DIR").reindex(event_hours)[inbound_map[out]],
                }
            )
            for site, out in mapping.items()
        )
        series["net_out"] = series.outbound - series.inbound
        series["t"] = (series.index - START_DATE).days
        daily = series.groupby("t", as_index=False)[["outbound", "inbound", "net_out"]].sum()
        daily.insert(0, "region", region)
        rows.append(daily)
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    build_evacuation_orders()
    build_wind_forecasts()
    print("Rebuilt orders and six-hour wind forecasts.")
