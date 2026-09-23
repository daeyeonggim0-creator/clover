"""
기관 N일 연속 순매수 종목 백테스트 (+ 외국인 동시 순매수 조건)

전략
----
1. 신호일 D: 기관(기관합계) 순매수 금액이 N일(기본 3일) 연속 양수가 되는 날
   - `--require-foreign` 옵션 또는 비교 모드에서는 같은 N일 동안 외국인(외국인합계)도
     매일 순매수였어야 신호로 인정
2. 진입: D+1 거래일 시가 매수
3. 청산: 진입일 포함 5거래일 보유 후 (D+5) 종가 매도
4. 수수료/세금 반영한 순수익률로 승률, 평균 수익률 등을 계산

데이터
------
- pykrx (KRX 정보데이터시스템) 에서 종목별 일별 OHLCV(수정주가)와 투자자별 순매수
  거래대금을 받아서 ./cache 에 저장 (두 번째 실행부터는 캐시 사용)
- 네트워크 없이 로직만 확인하려면 `--demo` 로 합성 데이터를 사용

사용 예
-------
    pip install pykrx pandas numpy

    # 최근 3년, KOSPI+KOSDAQ, "기관만" vs "기관+외국인" 비교 (기본)
    python backtest_institution_streak.py

    # 기관+외국인 동시 순매수 조건만 실행
    python backtest_institution_streak.py --mode both

    # 파라미터 변경
    python backtest_institution_streak.py --streak 3 --hold 5 --markets KOSPI \
        --min-trading-value 5e9 --start 2022-09-23 --end 2025-09-22

    # 합성 데이터로 동작 확인
    python backtest_institution_streak.py --demo

주의
----
- 종목 유니버스는 기간 시작일/종료일에 상장된 종목의 합집합입니다. 기간 중간에
  상장 후 폐지된 종목은 빠지므로 생존 편향이 일부 남습니다.
- 신호가 겹치는 경우(같은 종목을 보유 중일 때 다시 신호) 새 진입은 건너뜁니다.
  서로 다른 종목의 포지션은 동시에 보유할 수 있으며, 결과는 "거래 1건당" 통계입니다.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

INST_COL = "기관합계"
FRGN_COL = "외국인합계"


# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------
@dataclass
class Config:
    streak: int = 3  # 연속 순매수 일수
    hold: int = 5  # 보유 거래일 수 (진입일 포함)
    buy_fee: float = 0.00015  # 매수 수수료
    sell_fee: float = 0.00015  # 매도 수수료
    sell_tax: float = 0.0020  # 매도 시 거래세(+농특세). 연도/시장별로 다르니 필요 시 조정
    min_trading_value: float = 1e9  # 신호일 기준 20일 평균 거래대금 하한(원)
    min_net_buy: float = 0.0  # 하루 순매수 금액 하한(원). 0이면 '양수'면 인정
    allow_overlap: bool = False  # True면 같은 종목 보유 중에도 신호마다 진입


# ---------------------------------------------------------------------------
# 데이터 수집 (pykrx)
# ---------------------------------------------------------------------------
def _yyyymmdd(d: date | str) -> str:
    if isinstance(d, str):
        return d.replace("-", "")
    return d.strftime("%Y%m%d")


def get_universe(start: str, end: str, markets: list[str]) -> dict[str, str]:
    """기간 시작/종료 시점 상장 종목의 합집합 {ticker: market}."""
    from pykrx import stock

    universe: dict[str, str] = {}
    for d in (start, end):
        bday = stock.get_nearest_business_day_in_a_week(_yyyymmdd(d), prev=False)
        for m in markets:
            for t in stock.get_market_ticker_list(bday, market=m):
                universe.setdefault(t, m)
    return universe


def fetch_ticker(ticker: str, start: str, end: str, cache_dir: str,
                 retries: int = 3, sleep: float = 0.2) -> pd.DataFrame | None:
    """한 종목의 일별 OHLCV + 기관/외국인 순매수 거래대금 (캐시 사용)."""
    path = os.path.join(cache_dir, f"{ticker}_{_yyyymmdd(start)}_{_yyyymmdd(end)}.pkl")
    if os.path.exists(path):
        return pd.read_pickle(path)

    from pykrx import stock

    s, e = _yyyymmdd(start), _yyyymmdd(end)
    for attempt in range(retries):
        try:
            ohlcv = stock.get_market_ohlcv_by_date(s, e, ticker, adjusted=True)
            time.sleep(sleep)
            flow = stock.get_market_trading_value_by_date(s, e, ticker, on="순매수")
            time.sleep(sleep)
            break
        except Exception as exc:  # KRX 서버가 간헐적으로 실패함
            if attempt == retries - 1:
                print(f"  [skip] {ticker}: {exc}", file=sys.stderr)
                return None
            time.sleep(2 ** attempt)

    if ohlcv is None or ohlcv.empty or flow is None or flow.empty:
        return None

    ohlcv = ohlcv.rename(columns={"시가": "open", "고가": "high", "저가": "low",
                                  "종가": "close", "거래량": "volume", "거래대금": "value"})
    df = ohlcv[[c for c in ("open", "high", "low", "close", "volume", "value") if c in ohlcv]]
    df = df.join(flow[[INST_COL, FRGN_COL]].rename(
        columns={INST_COL: "inst", FRGN_COL: "frgn"}), how="left")
    if "value" not in df:
        df["value"] = df["close"] * df["volume"]  # 근사치
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    df.to_pickle(path)
    return df


def load_market_data(start: str, end: str, markets: list[str], cache_dir: str,
                     limit: int | None = None) -> dict[str, pd.DataFrame]:
    os.makedirs(cache_dir, exist_ok=True)
    universe = get_universe(start, end, markets)
    tickers = sorted(universe)
    if limit:
        tickers = tickers[:limit]
    print(f"유니버스: {len(tickers)}개 종목 ({', '.join(markets)})")

    data: dict[str, pd.DataFrame] = {}
    t0 = time.time()
    for i, t in enumerate(tickers, 1):
        df = fetch_ticker(t, start, end, cache_dir)
        if df is not None and len(df) > 0:
            data[t] = df
        if i % 100 == 0 or i == len(tickers):
            print(f"  {i}/{len(tickers)} 로드 ({time.time() - t0:.0f}s)")
    return data


# ---------------------------------------------------------------------------
# 합성 데이터 (--demo)
# ---------------------------------------------------------------------------
def make_demo_data(n_tickers: int = 300, n_days: int = 750, seed: int = 7) -> dict[str, pd.DataFrame]:
    """수급이 약간의 모멘텀을 갖도록 만든 가짜 데이터. 로직 검증용."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-09-26", periods=n_days)
    data = {}
    for k in range(n_tickers):
        # 기관/외국인 순매수: 자기상관 있는 AR(1)
        inst = np.zeros(n_days)
        frgn = np.zeros(n_days)
        for i in range(1, n_days):
            inst[i] = 0.5 * inst[i - 1] + rng.normal()
            frgn[i] = 0.5 * frgn[i - 1] + 0.3 * inst[i] + rng.normal()
        # 수익률: 최근 수급에 약하게 반응
        flow_signal = pd.Series(inst + frgn).rolling(3, min_periods=1).mean().shift(1).fillna(0).values
        ret = rng.normal(0, 0.025, n_days) + 0.0015 * flow_signal
        close = 10000 * np.exp(np.cumsum(ret))
        gap = rng.normal(0, 0.006, n_days)
        open_ = np.r_[close[0], close[:-1]] * np.exp(gap)
        volume = rng.integers(50_000, 2_000_000, n_days)
        df = pd.DataFrame({
            "open": open_.round(), "high": np.maximum(open_, close).round(),
            "low": np.minimum(open_, close).round(), "close": close.round(),
            "volume": volume, "value": close * volume,
            "inst": (inst * 1e8).round(), "frgn": (frgn * 1e8).round(),
        }, index=dates)
        df.index.name = "date"
        data[f"D{k:05d}"] = df
    return data


# ---------------------------------------------------------------------------
# 백테스트
# ---------------------------------------------------------------------------
def _streak(cond: pd.Series) -> pd.Series:
    """조건이 연속으로 True인 일수 (False인 날은 0)."""
    c = cond.astype(int)
    groups = (c == 0).cumsum()
    return c.groupby(groups).cumsum()


def backtest_ticker(ticker: str, df: pd.DataFrame, cfg: Config, require_foreign: bool) -> list[dict]:
    df = df.sort_index()
    n = len(df)
    if n < cfg.streak + cfg.hold + 1:
        return []

    cond = df["inst"].fillna(0) > cfg.min_net_buy
    if require_foreign:
        cond &= df["frgn"].fillna(0) > cfg.min_net_buy
    streak = _streak(cond).to_numpy()

    if cfg.allow_overlap:
        sig_idx = np.flatnonzero(streak >= cfg.streak)
    else:
        # 연속 N일에 '처음' 도달한 날만 신호 (4일째, 5일째 중복 신호 방지)
        sig_idx = np.flatnonzero(streak == cfg.streak)

    avg_value = df["value"].rolling(20, min_periods=5).mean().to_numpy()
    o = df["open"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    vol = df["volume"].to_numpy(dtype=float)
    dates = df.index

    trades = []
    busy_until = -1
    for i in sig_idx:
        entry_i = i + 1
        exit_i = i + cfg.hold  # 진입일 포함 hold 거래일째 종가
        if exit_i >= n:
            break
        if not cfg.allow_overlap and entry_i <= busy_until:
            continue
        if not (avg_value[i] >= cfg.min_trading_value):
            continue
        if o[entry_i] <= 0 or vol[entry_i] <= 0 or c[exit_i] <= 0:
            continue  # 거래정지 등
        entry, exit_ = o[entry_i], c[exit_i]
        gross = exit_ / entry - 1
        net = exit_ * (1 - cfg.sell_fee - cfg.sell_tax) / (entry * (1 + cfg.buy_fee)) - 1
        trades.append({
            "ticker": ticker,
            "signal_date": dates[i],
            "entry_date": dates[entry_i],
            "exit_date": dates[exit_i],
            "entry_price": entry,
            "exit_price": exit_,
            "inst_streak_sum": df["inst"].iloc[i - cfg.streak + 1:i + 1].sum(),
            "frgn_streak_sum": df["frgn"].iloc[i - cfg.streak + 1:i + 1].sum(),
            "gross_ret": gross,
            "net_ret": net,
        })
        busy_until = exit_i
    return trades


def run_backtest(data: dict[str, pd.DataFrame], cfg: Config, require_foreign: bool) -> pd.DataFrame:
    rows = []
    for t, df in data.items():
        rows.extend(backtest_ticker(t, df, cfg, require_foreign))
    trades = pd.DataFrame(rows)
    if not trades.empty:
        trades = trades.sort_values(["entry_date", "ticker"]).reset_index(drop=True)
    return trades


def baseline_returns(data: dict[str, pd.DataFrame], cfg: Config) -> pd.Series:
    """비교 기준: 유동성 조건만 만족하는 모든 종목-일에 같은 방식(D+1 시가 → D+hold 종가)으로 진입."""
    out = []
    cost = (1 - cfg.sell_fee - cfg.sell_tax) / (1 + cfg.buy_fee)
    for df in data.values():
        df = df.sort_index()
        entry = df["open"].shift(-1)
        exit_ = df["close"].shift(-cfg.hold)
        avg_value = df["value"].rolling(20, min_periods=5).mean()
        ok = (avg_value >= cfg.min_trading_value) & (entry > 0) & (exit_ > 0) & (df["volume"].shift(-1) > 0)
        out.append((exit_ / entry * cost - 1)[ok])
    return pd.concat(out) if out else pd.Series(dtype=float)


# ---------------------------------------------------------------------------
# 결과 요약
# ---------------------------------------------------------------------------
def summarize(ret: pd.Series) -> dict:
    ret = ret.dropna()
    if ret.empty:
        return {"거래수": 0}
    wins, losses = ret[ret > 0], ret[ret <= 0]
    pf = wins.sum() / -losses.sum() if losses.sum() < 0 else np.inf
    return {
        "거래수": len(ret),
        "승률": len(wins) / len(ret),
        "평균수익률": ret.mean(),
        "중앙값": ret.median(),
        "표준편차": ret.std(),
        "평균이익": wins.mean() if len(wins) else np.nan,
        "평균손실": losses.mean() if len(losses) else np.nan,
        "손익비": (wins.mean() / -losses.mean()) if len(wins) and len(losses) and losses.mean() < 0 else np.nan,
        "Profit Factor": pf,
        "최대수익": ret.max(),
        "최대손실": ret.min(),
    }


def fmt_summary(name: str, s: dict) -> str:
    if s.get("거래수", 0) == 0:
        return f"[{name}] 거래 없음"
    pct = lambda x: f"{x * 100:+.2f}%" if pd.notna(x) else "  n/a"
    return (
        f"[{name}]\n"
        f"  거래수        : {s['거래수']:,}\n"
        f"  승률          : {s['승률'] * 100:.2f}%\n"
        f"  평균 수익률   : {pct(s['평균수익률'])}   (중앙값 {pct(s['중앙값'])}, 표준편차 {s['표준편차'] * 100:.2f}%)\n"
        f"  평균 이익/손실: {pct(s['평균이익'])} / {pct(s['평균손실'])}   손익비 {s['손익비']:.2f}\n"
        f"  Profit Factor : {s['Profit Factor']:.2f}\n"
        f"  최대 수익/손실: {pct(s['최대수익'])} / {pct(s['최대손실'])}"
    )


def yearly_table(trades: pd.DataFrame) -> pd.DataFrame:
    g = trades.groupby(trades["entry_date"].dt.year.rename("연도"))["net_ret"]
    return pd.DataFrame({
        "거래수": g.size(),
        "승률(%)": g.apply(lambda r: (r > 0).mean() * 100).round(2),
        "평균(%)": (g.mean() * 100).round(3),
        "중앙값(%)": (g.median() * 100).round(3),
    })


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    today = date.today()
    p = argparse.ArgumentParser(description="기관(+외국인) 연속 순매수 백테스트")
    p.add_argument("--start", default=(today - timedelta(days=365 * 3)).isoformat(), help="YYYY-MM-DD (기본: 3년 전)")
    p.add_argument("--end", default=(today - timedelta(days=1)).isoformat(), help="YYYY-MM-DD (기본: 어제)")
    p.add_argument("--markets", nargs="+", default=["KOSPI", "KOSDAQ"], choices=["KOSPI", "KOSDAQ", "KONEX"])
    p.add_argument("--mode", choices=["compare", "inst", "both"], default="compare",
                   help="inst: 기관만 / both: 기관+외국인 동시 / compare: 둘 다 실행해서 비교 (기본)")
    p.add_argument("--require-foreign", action="store_true", help="--mode both 와 같음")
    p.add_argument("--streak", type=int, default=3, help="연속 순매수 일수 (기본 3)")
    p.add_argument("--hold", type=int, default=5, help="보유 거래일 수 (기본 5)")
    p.add_argument("--min-trading-value", type=float, default=1e9, help="20일 평균 거래대금 하한, 원 (기본 10억)")
    p.add_argument("--min-net-buy", type=float, default=0.0, help="일별 순매수 금액 하한, 원 (기본 0)")
    p.add_argument("--buy-fee", type=float, default=0.00015)
    p.add_argument("--sell-fee", type=float, default=0.00015)
    p.add_argument("--sell-tax", type=float, default=0.0020)
    p.add_argument("--allow-overlap", action="store_true", help="같은 종목 보유 중에도 재진입 허용")
    p.add_argument("--cache-dir", default="cache")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--limit", type=int, default=None, help="테스트용: 앞에서부터 N개 종목만")
    p.add_argument("--demo", action="store_true", help="합성 데이터로 실행 (네트워크 불필요)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.require_foreign:
        args.mode = "both"
    cfg = Config(streak=args.streak, hold=args.hold, buy_fee=args.buy_fee, sell_fee=args.sell_fee,
                 sell_tax=args.sell_tax, min_trading_value=args.min_trading_value,
                 min_net_buy=args.min_net_buy, allow_overlap=args.allow_overlap)

    if args.demo:
        print("*** 합성 데이터(--demo) 사용: 결과는 실제 시장과 무관합니다 ***")
        data = make_demo_data()
    else:
        # 신호 계산용 워밍업(20일 평균 거래대금)과 마지막 보유기간을 위해 앞뒤로 여유를 둠
        start = (datetime.fromisoformat(args.start) - timedelta(days=45)).date().isoformat()
        data = load_market_data(start, args.end, args.markets, args.cache_dir, args.limit)
        lo = pd.Timestamp(args.start)
        data = {t: df for t, df in data.items() if (df.index >= lo).any()}

    scenarios = {
        "inst": [("기관 %d일 연속 순매수" % cfg.streak, False)],
        "both": [("기관+외국인 %d일 동시 연속 순매수" % cfg.streak, True)],
        "compare": [("기관 %d일 연속 순매수" % cfg.streak, False),
                    ("기관+외국인 %d일 동시 연속 순매수" % cfg.streak, True)],
    }[args.mode]

    if args.demo:
        idx = next(iter(data.values())).index
        args.start, args.end = idx[0].date().isoformat(), idx[-1].date().isoformat()
    print(f"\n기간 {args.start} ~ {args.end} | 신호일 D → D+1 시가 매수 → 진입일 포함 {cfg.hold}거래일째 종가 매도")
    print(f"비용: 매수 {cfg.buy_fee:.3%}, 매도 {cfg.sell_fee:.3%} + 세금 {cfg.sell_tax:.3%} | "
          f"20일 평균 거래대금 ≥ {cfg.min_trading_value / 1e8:,.0f}억\n")

    os.makedirs(args.out_dir, exist_ok=True)
    lo = pd.Timestamp(args.start) if not args.demo else pd.Timestamp.min

    rows = {}
    for name, req_frgn in scenarios:
        trades = run_backtest(data, cfg, req_frgn)
        if not trades.empty:
            trades = trades[trades["signal_date"] >= lo].reset_index(drop=True)
        s = summarize(trades["net_ret"] if not trades.empty else pd.Series(dtype=float))
        rows[name] = s
        print(fmt_summary(name, s))
        if not trades.empty:
            print("  연도별:")
            print(yearly_table(trades).to_string().replace("\n", "\n    ").join(["    ", ""]))
            fname = os.path.join(args.out_dir, f"trades_{'inst_frgn' if req_frgn else 'inst'}.csv")
            trades.to_csv(fname, index=False, encoding="utf-8-sig")
            print(f"  거래내역 저장: {fname}")
        print()

    base = baseline_returns(data, cfg)
    if not args.demo:
        base = base[base.index >= lo]
    rows["기준선(무조건 진입)"] = summarize(base)
    print(fmt_summary("기준선: 조건 없이 모든 종목-일 진입", rows["기준선(무조건 진입)"]))

    table = pd.DataFrame(rows).T
    table["거래수"] = table["거래수"].astype(int)
    for col in ("승률", "평균수익률", "중앙값", "평균이익", "평균손실"):
        if col in table:
            table[col] = (table[col].astype(float) * 100).round(3)
    print("\n=== 비교 (수익률·승률 단위 %) ===")
    print(table[[c for c in ("거래수", "승률", "평균수익률", "중앙값", "손익비", "Profit Factor") if c in table]]
          .to_string(float_format=lambda x: f"{x:,.2f}"))
    table.to_csv(os.path.join(args.out_dir, "summary.csv"), encoding="utf-8-sig")


if __name__ == "__main__":
    main()
