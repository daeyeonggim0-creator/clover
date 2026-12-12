"""
고점 대비 하락률 - 4대 지수(코스피, 코스닥, S&P 500, 나스닥 종합) 매일 자동 기록

하는 일
-------
1. Yahoo Finance 에서 각 지수의 최근 종가를 받아옵니다. (별도 패키지 불필요, 표준 라이브러리만 사용)
2. data/highs.json 에 저장된 "최고점(고정)" 대비 하락률을 계산합니다.
   - 종가가 저장된 최고점을 넘으면 최고점과 기록일을 자동으로 갱신합니다.
3. data/history.csv 에 오늘(KST) 날짜로 기록을 저장합니다. 같은 날 다시 실행하면 덮어씁니다.
4. docs/index.html 에 모바일용 화면(카드 + 날짜별 기록)을 생성합니다.
5. TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 환경변수가 있으면 텔레그램으로 요약을 보냅니다.

사용 예
-------
    python index_drawdown.py                      # 받아와서 기록 + 화면 생성
    python index_drawdown.py --set-high KOSPI 9385.59 2026-06-19   # 최고점 수정 ("수정" 버튼)
    python index_drawdown.py --demo               # 네트워크 없이 합성 데이터로 동작 확인
    python index_drawdown.py --render-only        # 기록은 그대로, 화면만 다시 생성

GitHub Actions(.github/workflows/daily-drawdown.yml)가 평일 매일 두 번 자동 실행합니다.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
HIGHS_PATH = os.path.join(DATA_DIR, "highs.json")
HISTORY_PATH = os.path.join(DATA_DIR, "history.csv")
HTML_PATH = os.path.join(ROOT, "docs", "index.html")

KST = timezone(timedelta(hours=9))

# key, 화면 이름, 짧은 이름(기록 표), Yahoo 심볼
INDICES = [
    ("KOSPI", "코스피", "코스피", "^KS11"),
    ("KOSDAQ", "코스닥", "코스닥", "^KQ11"),
    ("SP500", "S&P 500", "S&P 500", "^GSPC"),
    ("NASDAQ", "나스닥 종합", "나스닥", "^IXIC"),
]

# 처음 실행할 때 쓰는 최고점(고정) 값. 이후에는 data/highs.json 이 기준입니다.
DEFAULT_HIGHS = {
    "KOSPI": {"high": 9385.59, "date": "2026-06-19"},
    "KOSDAQ": {"high": 1229.42, "date": "2026-06-19"},
    "SP500": {"high": 7844.52, "date": "2026-10-06"},
    "NASDAQ": {"high": 27722.75, "date": "2026-10-06"},
}

HISTORY_FIELDS = ["date"] + [f"{k}_{c}" for k, *_ in INDICES for c in ("close", "dd")]


# ---------------------------------------------------------------------------
# 계산
# ---------------------------------------------------------------------------
def drawdown_pct(price: float, high: float) -> float:
    """고점 대비 하락률(%). 고점 이상이면 0."""
    return min(0.0, (price / high - 1.0) * 100.0)


def recovery_pct(price: float, high: float) -> float:
    """고점까지 회복하려면 올라야 하는 비율(%)."""
    return max(0.0, (high / price - 1.0) * 100.0)


def status_label(dd: float) -> str:
    if dd >= 0:
        return "신고가"
    if dd > -10:
        return "하락"
    if dd > -20:
        return "조정 구간"
    return "약세장"


# ---------------------------------------------------------------------------
# 데이터 받아오기
# ---------------------------------------------------------------------------
def fetch_daily_closes(symbol: str, rng: str = "3mo") -> list[tuple[str, float]]:
    """Yahoo Finance 차트 API에서 (날짜, 종가) 목록을 오래된 순으로 반환."""
    url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/"
        + urllib.parse.quote(symbol)
        + f"?range={rng}&interval=1d"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.load(resp)

    result = payload["chart"]["result"][0]
    offset = result["meta"].get("gmtoffset", 0)
    stamps = result.get("timestamp") or []
    closes = result["indicators"]["quote"][0].get("close") or []

    out: dict[str, float] = {}
    for ts, close in zip(stamps, closes):
        if close is None:
            continue
        day = datetime.fromtimestamp(ts + offset, tz=timezone.utc).date().isoformat()
        out[day] = round(float(close), 2)

    # 장중이라 오늘 봉이 비어 있으면 현재가(regularMarketPrice)로 보충
    meta = result["meta"]
    price, mtime = meta.get("regularMarketPrice"), meta.get("regularMarketTime")
    if price is not None and mtime is not None:
        day = datetime.fromtimestamp(mtime + offset, tz=timezone.utc).date().isoformat()
        out.setdefault(day, round(float(price), 2))

    if not out:
        raise RuntimeError(f"{symbol}: 데이터가 비어 있습니다")
    return sorted(out.items())


def demo_closes(key: str) -> list[tuple[str, float]]:
    """네트워크 없이 확인용: 스크린샷과 같은 현재가로 끝나는 합성 데이터."""
    last = {"KOSPI": 5064.32, "KOSDAQ": 707.88, "SP500": 7066.17, "NASDAQ": 23587.96}[key]
    today = datetime.now(KST).date()
    rows, d, i = [], today - timedelta(days=40), 0
    while d <= today:
        if d.weekday() < 5:
            rows.append((d.isoformat(), last * (1 + 0.002 * ((i * 7) % 11 - 5))))
            i += 1
        d += timedelta(days=1)
    rows[-1] = (rows[-1][0], last)
    return [(day, round(v, 2)) for day, v in rows]


# ---------------------------------------------------------------------------
# 저장소
# ---------------------------------------------------------------------------
def load_highs() -> dict:
    if os.path.exists(HIGHS_PATH):
        with open(HIGHS_PATH, encoding="utf-8") as f:
            highs = json.load(f)
    else:
        highs = {}
    for key, val in DEFAULT_HIGHS.items():
        highs.setdefault(key, dict(val))
    return highs


def save_highs(highs: dict) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(HIGHS_PATH, "w", encoding="utf-8") as f:
        json.dump(highs, f, ensure_ascii=False, indent=2)
        f.write("\n")


def load_history() -> list[dict]:
    if not os.path.exists(HISTORY_PATH):
        return []
    with open(HISTORY_PATH, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_history(rows: list[dict]) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    rows = sorted(rows, key=lambda r: r["date"])
    with open(HISTORY_PATH, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in HISTORY_FIELDS})


# ---------------------------------------------------------------------------
# 업데이트
# ---------------------------------------------------------------------------
def update(demo: bool = False) -> tuple[str, list[dict]]:
    highs = load_highs()
    today = datetime.now(KST).date().isoformat()
    snapshot: list[dict] = []
    row = {"date": today}
    errors = []

    for key, name, short, symbol in INDICES:
        try:
            closes = demo_closes(key) if demo else fetch_daily_closes(symbol)
        except Exception as exc:  # 한 지수가 실패해도 나머지는 기록
            errors.append(f"{name}({symbol}): {exc}")
            continue

        h = highs[key]
        # 저장된 고점 기록일 이후 종가가 고점을 넘으면 고점 갱신
        for day, close in closes:
            if day > h["date"] and close > h["high"]:
                h["high"], h["date"] = close, day

        price_date, price = closes[-1]
        dd = drawdown_pct(price, h["high"])
        snapshot.append(
            {
                "key": key,
                "name": name,
                "short": short,
                "price": price,
                "price_date": price_date,
                "high": h["high"],
                "high_date": h["date"],
                "dd": dd,
                "recovery": recovery_pct(price, h["high"]),
                "diff": h["high"] - price,
                "status": status_label(dd),
            }
        )
        row[f"{key}_close"] = f"{price:.2f}"
        row[f"{key}_dd"] = f"{dd:.2f}"

    for e in errors:
        print("경고:", e, file=sys.stderr)
    if not snapshot:
        raise SystemExit("모든 지수를 받아오지 못했습니다.")

    # 실패한 지수는 같은 날 이전 기록이 있으면 유지
    old = load_history()
    prev_today = next((r for r in old if r["date"] == today), {})
    history = [r for r in old if r["date"] != today] + [{**prev_today, **row}]
    save_highs(highs)
    save_history(history)
    return today, snapshot


def snapshot_from_files() -> tuple[str, list[dict]]:
    """기록 파일의 마지막 줄로 화면용 데이터를 만든다(--render-only)."""
    highs, history = load_highs(), load_history()
    if not history:
        raise SystemExit("기록이 없습니다. 먼저 한 번 실행하세요.")
    last = history[-1]
    snap = []
    for key, name, short, _ in INDICES:
        if not last.get(f"{key}_close"):
            continue
        price, h = float(last[f"{key}_close"]), highs[key]
        dd = drawdown_pct(price, h["high"])
        snap.append(
            dict(key=key, name=name, short=short, price=price, price_date=last["date"],
                 high=h["high"], high_date=h["date"], dd=dd,
                 recovery=recovery_pct(price, h["high"]), diff=h["high"] - price,
                 status=status_label(dd))
        )
    return last["date"], snap


# ---------------------------------------------------------------------------
# 출력
# ---------------------------------------------------------------------------
def text_summary(today: str, snap: list[dict]) -> str:
    lines = [f"고점 대비 하락률 ({today})"]
    for s in snap:
        lines.append(
            f"{s['short']}: {s['dd']:.2f}% [{s['status']}]  {s['price']:,.2f}"
            f"  (고점 {s['high']:,.2f}, 회복까지 +{s['recovery']:.2f}%)"
        )
    return "\n".join(lines)


def send_telegram(text: str) -> None:
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return
    data = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
    try:
        urllib.request.urlopen(
            f"https://api.telegram.org/bot{token}/sendMessage", data=data, timeout=30
        )
        print("텔레그램 전송 완료")
    except Exception as exc:
        print("텔레그램 전송 실패:", exc, file=sys.stderr)


def render_html(today: str, snap: list[dict]) -> str:
    esc = html.escape
    cards = []
    for s in snap:
        width = min(100.0, -s["dd"] / 40.0 * 100.0)
        badge = "badge strong" if s["status"] == "약세장" else "badge"
        cards.append(f"""
    <section class="card">
      <div class="row"><h2>{esc(s['name'])}</h2><span class="{badge}">{esc(s['status'])}</span></div>
      <div class="dd">{s['dd']:.2f}%</div>
      <div class="bar"><div style="width:{width:.1f}%"></div></div>
      <div class="ticks"><span>0%</span><span>-10%</span><span>-20%</span><span>-30%</span><span>-40%</span></div>
      <div class="high">
        <div class="label">최고점 (고정)</div>
        <div class="value">{s['high']:,.2f}</div>
        <div class="sub">{esc(s['high_date'])} 기록</div>
      </div>
      <div class="label">현재가 <span class="sub">({esc(s['price_date'])} 종가)</span></div>
      <div class="price">{s['price']:,.2f}</div>
      <p class="note">고점까지 +{s['recovery']:.2f}% 올라야 회복 · 차이 {s['diff']:,.2f}</p>
    </section>""")

    history = load_history()[::-1][:60]
    head = "".join(f"<th>{esc(short)}</th>" for _, _, short, _ in INDICES)
    body = []
    for r in history:
        cells = []
        for key, *_ in INDICES:
            if r.get(f"{key}_close"):
                cells.append(
                    f'<td><b>{float(r[key + "_dd"]):.2f}%</b>'
                    f'<span>{float(r[key + "_close"]):,.2f}</span></td>'
                )
            else:
                cells.append("<td>-</td>")
        body.append(f"<tr><td class='d'>{esc(r['date'])}</td>{''.join(cells)}</tr>")

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>고점 대비 하락률</title>
<meta name="theme-color" content="#0f9d58">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-title" content="하락률">
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><rect width='100' height='100' rx='22' fill='%230f9d58'/><path d='M18 30 L42 55 L58 42 L82 72' stroke='white' stroke-width='10' fill='none' stroke-linecap='round' stroke-linejoin='round'/></svg>">
<style>
  :root {{ --green:#0f9d58; --blue:#2463d6; --ink:#111; --muted:#666; --line:#e3e3e3; --soft:#eaf6ee; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo","Noto Sans KR",sans-serif;
         color:var(--ink); background:#f6f7f6; }}
  header {{ background:var(--green); color:#fff; padding:20px 18px; }}
  header h1 {{ margin:0 0 6px; font-size:26px; }}
  header p {{ margin:4px 0; opacity:.92; }}
  main {{ max-width:560px; margin:0 auto; padding:14px; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:16px; padding:18px; margin-bottom:14px; }}
  .row {{ display:flex; justify-content:space-between; align-items:center; }}
  h2 {{ margin:0; font-size:19px; }}
  .badge {{ background:var(--soft); color:#1d5e37; border-radius:999px; padding:4px 12px; font-size:13px; font-weight:600; }}
  .badge.strong {{ background:var(--blue); color:#fff; }}
  .dd {{ color:var(--blue); font-size:42px; font-weight:800; margin:6px 0 8px; font-variant-numeric:tabular-nums; }}
  .bar {{ height:10px; background:var(--soft); border-radius:999px; overflow:hidden; }}
  .bar div {{ height:100%; background:var(--blue); border-radius:999px; }}
  .ticks {{ display:flex; justify-content:space-between; color:var(--muted); font-size:12px; margin:6px 0 14px; }}
  .high {{ background:var(--soft); border-radius:12px; padding:12px 14px; margin-bottom:12px; }}
  .label {{ color:var(--muted); font-size:13px; margin-bottom:4px; }}
  .value {{ font-size:22px; font-weight:700; }}
  .sub {{ color:var(--muted); font-size:12px; }}
  .price {{ border:1px solid var(--line); border-radius:12px; padding:12px 14px; font-size:20px; }}
  .note {{ color:var(--muted); font-size:13px; margin:10px 0 0; }}
  h3 {{ font-size:24px; margin:26px 0 6px; }}
  .hint {{ color:var(--muted); margin:0 0 12px; }}
  .tbl {{ overflow-x:auto; background:#fff; border:1px solid var(--line); border-radius:16px; }}
  table {{ border-collapse:collapse; width:100%; font-size:13px; }}
  th, td {{ padding:9px 8px; text-align:right; border-bottom:1px solid var(--line); white-space:nowrap; }}
  th {{ color:var(--blue); font-weight:700; }}
  th:first-child, td.d {{ text-align:left; }}
  td b {{ color:var(--blue); display:block; }}
  td span {{ color:var(--muted); }}
</style>
</head>
<body>
<header>
  <h1>고점 대비 하락률</h1>
  <p>매일 자동으로 종가를 받아 최고점에서 몇 % 내려왔는지 계산합니다.</p>
  <p>오늘 {esc(today)}</p>
</header>
<main>
{''.join(cards)}
  <h3>날짜별 기록</h3>
  <p class="hint">저장한 날의 하락률은 그날 기준 고점으로 계산된 값입니다.</p>
  <div class="tbl"><table>
    <thead><tr><th>날짜</th>{head}</tr></thead>
    <tbody>{''.join(body)}</tbody>
  </table></div>
</main>
</body>
</html>
"""


def write_html(today: str, snap: list[dict]) -> None:
    os.makedirs(os.path.dirname(HTML_PATH), exist_ok=True)
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(render_html(today, snap))


# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="4대 지수 고점 대비 하락률 기록")
    p.add_argument("--demo", action="store_true", help="네트워크 없이 합성 데이터로 실행")
    p.add_argument("--render-only", action="store_true", help="받아오지 않고 화면만 다시 생성")
    p.add_argument("--set-high", nargs=3, metavar=("KEY", "HIGH", "DATE"),
                   help="최고점 수정. KEY: " + ", ".join(k for k, *_ in INDICES))
    p.add_argument("--no-telegram", action="store_true")
    args = p.parse_args()

    if args.set_high:
        key, high, day = args.set_high
        key = key.upper()
        if key not in DEFAULT_HIGHS:
            raise SystemExit(f"KEY는 {', '.join(DEFAULT_HIGHS)} 중 하나")
        date.fromisoformat(day)
        highs = load_highs()
        highs[key] = {"high": float(high), "date": day}
        save_highs(highs)
        print(f"{key} 최고점 = {float(high):,.2f} ({day})")
        if load_history():
            write_html(*snapshot_from_files())
        return

    if args.render_only:
        today, snap = snapshot_from_files()
    else:
        today, snap = update(demo=args.demo)

    write_html(today, snap)
    summary = text_summary(today, snap)
    print(summary)
    if not args.render_only and not args.no_telegram and not args.demo:
        send_telegram(summary)


if __name__ == "__main__":
    main()
