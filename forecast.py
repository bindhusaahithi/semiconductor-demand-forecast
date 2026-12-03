"""Three-month demand forecast. Uses only Python's standard library.

Run `python3 forecast.py --demo` for clearly labelled synthetic data, or
`python3 forecast.py` to download the current FRED series.
"""
import argparse
import csv
import io
import math
import os
import urllib.request
from datetime import date

SERIES = {"demand": "A34SNO", "indpro": "INDPRO", "chip_price": "PCU33443344"}
H = 3


def month_add(ym, count):
    y, m = map(int, ym.split("-"))
    n = y * 12 + m - 1 + count
    return f"{n // 12:04d}-{n % 12 + 1:02d}"


def fetch_series(code):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
    with urllib.request.urlopen(url, timeout=20) as response:
        rows = csv.DictReader(io.TextIOWrapper(response, encoding="utf-8"))
        out = {}
        for row in rows:
            raw = row.get(code, "")
            if raw and raw != ".":
                out[row["observation_date"][:7]] = float(raw)
        return out


def demo_data():
    """Deterministic simulated monthly series; these are not observed FRED data."""
    out = {name: {} for name in SERIES}
    for i in range(180):
        ym = month_add("2010-01", i)
        cycle = math.sin(i / 8) * 0.025 + math.sin(i / 23) * 0.02
        out["demand"][ym] = 10000 * (1.003 ** i) * (1 + cycle)
        out["indpro"][ym] = 80 * (1.0018 ** i) * (1 + cycle * 0.45)
        out["chip_price"][ym] = 95 * (1.0008 ** i) * (1 + math.sin(i / 11) * 0.018)
    return out


def solve(a, b):
    """Solve a small linear system by Gaussian elimination with pivoting."""
    n = len(b)
    m = [list(map(float, a[i])) + [float(b[i])] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            m[col][col] += 1e-8
            pivot = col
        m[col], m[pivot] = m[pivot], m[col]
        scale = m[col][col]
        m[col] = [v / scale for v in m[col]]
        for r in range(n):
            if r != col:
                factor = m[r][col]
                m[r] = [m[r][k] - factor * m[col][k] for k in range(n + 1)]
    return [m[i][-1] for i in range(n)]


def fit_predict(train, x):
    # Include an intercept, then solve the ordinary least squares normal equations.
    xs = [[1.0] + row[0] for row in train]
    ys = [row[1] for row in train]
    xtx = [[sum(v[i] * v[j] for v in xs) for j in range(4)] for i in range(4)]
    xty = [sum(v[i] * y for v, y in zip(xs, ys)) for i in range(4)]
    beta = solve(xtx, xty)
    return beta[0] + sum(beta[i + 1] * x[i] for i in range(3))


def write_csv(filename, headers, rows):
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def svg_chart(filename, title, series, colors, note):
    """Write a lightweight, dependency-free SVG line chart."""
    width, height = 1000, 520
    left, right, top, bottom = 80, 30, 76, 72
    values = [v for _, points in series for _, v in points]
    lo, hi = min(values), max(values)
    pad = (hi - lo) * .08 or 1
    lo, hi = lo-pad, hi+pad
    n = max(len(points) for _, points in series)
    def xy(i, v):
        x = left + i * (width-left-right) / max(n-1, 1)
        y = top + (hi-v) * (height-top-bottom) / (hi-lo)
        return x, y
    bits = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            f'<text x="{left}" y="40" font-family="Arial" font-size="23" font-weight="700" fill="#14243a">{title}</text>']
    for j in range(5):
        y = top + j*(height-top-bottom)/4
        val = hi - j*(hi-lo)/4
        bits += [f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#e8edf3"/>',
                 f'<text x="{left-10}" y="{y+5:.1f}" text-anchor="end" font-family="Arial" font-size="12" fill="#617187">{val:,.0f}</text>']
    for (label, points), color in zip(series, colors):
        coords = [xy(i, v) for i, (_, v) in enumerate(points)]
        d = " ".join(("M" if i == 0 else "L") + f"{x:.1f},{y:.1f}" for i, (x,y) in enumerate(coords))
        bits.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round"/>')
    for i, (label, _) in enumerate(series):
        x = left + i*190
        bits += [f'<line x1="{x}" y1="{height-34}" x2="{x+24}" y2="{height-34}" stroke="{colors[i]}" stroke-width="4"/>',
                 f'<text x="{x+32}" y="{height-29}" font-family="Arial" font-size="13" fill="#26384d">{label}</text>']
    bits.append(f'<text x="{left}" y="{height-8}" font-family="Arial" font-size="12" fill="#69798c">{note}</text>')
    bits.append('</svg>')
    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(bits))


def make_visuals(history, back, forecast, scenarios, demo):
    os.makedirs("images", exist_ok=True)
    hist = [(r[0], r[1]) for r in history]
    fc = [(r[0], float(r[1])) for r in forecast]
    # Add a connecting history point so the forecast starts visibly at the last observation.
    fc = [(history[-1][0], history[-1][1])] + fc
    note = "SIMULATED DEMO DATA" if demo else "Source: FRED; latest values downloaded at run time"
    svg_chart("images/demand_forecast.svg", "Monthly demand and 3-month forecast",
              [("Historical demand", hist[-60:]), ("Forecast", fc)], ["#1769aa", "#e07a28"], note)
    bseries = [("Actual", [(r[0], float(r[1])) for r in back]),
               ("Model", [(r[0], float(r[2])) for r in back]),
               ("Naive", [(r[0], float(r[3])) for r in back])]
    svg_chart("images/backtest.svg", "Backtest: model vs naive baseline", bseries,
              ["#1769aa", "#169873", "#be5a5a"], note)
    base = [(r[0], float(r[1])) for r in forecast]
    low = [(m, v*.9) for m,v in base]
    high = [(m, v*1.1) for m,v in base]
    svg_chart("images/scenarios.svg", "Demand scenarios (±10%)",
              [("-10%", low), ("Base", base), ("+10%", high)],
              ["#be5a5a", "#1769aa", "#169873"], note)
    with open("dashboard.html", "w", encoding="utf-8") as f:
        f.write('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Demand Forecast Dashboard</title><style>body{margin:0;background:#f3f6fa;color:#14243a;font:16px Arial,sans-serif}.wrap{max-width:1120px;margin:auto;padding:32px 20px}h1{margin:0 0 8px}.sub{color:#617187;margin:0 0 24px}.grid{display:grid;gap:18px}.card{background:#fff;border:1px solid #e3e9f0;border-radius:14px;padding:18px;box-shadow:0 4px 16px #24364a0b}.card img{width:100%;height:auto}.tag{display:inline-block;background:#fff1d8;color:#784a00;border-radius:99px;padding:6px 10px;font-size:12px;font-weight:bold;margin:14px 0}</style><div class="wrap"><h1>Semiconductor linked demand forecast</h1><p class="sub">Three month outlook for US computer and electronic product orders</p>''')
        if demo:
            f.write('<div class="tag">DEMO • SIMULATED DATA • NOT A REAL FORECAST</div>')
        for title, image in (("Demand outlook", "demand_forecast.svg"), ("Backtest", "backtest.svg"), ("Scenarios", "scenarios.svg")):
            f.write(f'<section class="card"><h2>{title}</h2><img src="images/{image}" alt="{title} chart"></section>')
        f.write('</div></html>')


def run(data, demo=False):
    months = sorted(set.intersection(*(set(s) for s in data.values())))
    if len(months) < 36:
        raise ValueError(f"Only {len(months)} complete months available; need at least 36")
    history = [(m, *(data[k][m] for k in SERIES)) for m in months]
    # Three-month percentage changes. A target at t uses source changes through t-3.
    growth = {k: {} for k in SERIES}
    for i in range(H, len(months)):
        m, old = months[i], months[i-H]
        for k in SERIES:
            growth[k][m] = data[k][m] / data[k][old] - 1
    table = []
    for i in range(2 * H, len(months)):
        m, feature_month = months[i], months[i-H]
        if all(feature_month in growth[k] for k in SERIES) and m in growth["demand"]:
            table.append((m, [growth[k][feature_month] for k in SERIES], growth["demand"][m]))
    back = []
    for idx in range(max(0, len(table)-24), len(table)):
        target_month, x, _ = table[idx]
        cutoff = month_add(target_month, -H)
        train = [(r[1], r[2]) for r in table[:idx] if r[0] <= cutoff]
        if len(train) < 12:
            continue
        base_month = month_add(target_month, -H)
        base = data["demand"].get(base_month)
        if base is None:
            continue
        pred = base * (1 + fit_predict(train, x))
        back.append((target_month, data["demand"][target_month], pred, base))
    if not back:
        raise ValueError("Not enough history to produce a backtest")
    write_csv("history.csv", ["date", *SERIES], history)
    write_csv("backtest.csv", ["date", "actual", "model", "naive"], back)
    for col, pos in (("model", 2), ("naive", 3)):
        mape = sum(abs(r[pos] / r[1] - 1) for r in back) / len(back) * 100
        print(f"{col} average % error: {mape:.2f}")

    train_all = [(r[1], r[2]) for r in table]
    forecast = []
    last_i = len(months)-1
    for step in range(1, H+1):
        feature_month = months[last_i - H + step]
        x = [growth[k][feature_month] for k in SERIES]
        base_month = months[last_i - H + step]
        estimate = data["demand"][base_month] * (1 + fit_predict(train_all, x))
        forecast.append((month_add(months[-1], step), estimate))
    write_csv("forecast.csv", ["date", "forecast_demand"], forecast)
    scenarios = []
    for d in (-.10, 0, .10):
        for c in (-.10, 0, .10):
            for m, value in forecast:
                demand = value * (1+d)
                scenarios.append((m, f"{d:+.0%}", f"{c:+.0%}", demand, demand*(1+c)))
    write_csv("scenarios.csv", ["date", "demand_change", "cost_change", "demand", "spend_index"], scenarios)
    make_visuals(history, back, forecast, scenarios, demo)
    print("\nForecast (synthetic demo data)" if demo else "\nForecast (FRED data)")
    for m, value in forecast:
        print(f"{m}-01  {value:,.2f}")
    if demo:
        print("\nDEMO ONLY: simulated data; do not present these results as real findings.")
    print("\nWrote history.csv, backtest.csv, forecast.csv, scenarios.csv, dashboard.html, and images/*.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="use simulated data without internet")
    args = parser.parse_args()
    try:
        series = demo_data() if args.demo else {name: fetch_series(code) for name, code in SERIES.items()}
        run(series, demo=args.demo)
    except Exception as exc:
        raise SystemExit(f"Forecast failed: {exc}")
