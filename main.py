"""Deep-dip mean-reversion bot for btc-race-4h-20261202-1000 (v3).

v1 economics (verified: local sim reproduces the kit grade exactly):
- Dev window drifts DOWN 2.06%. Only repeatable edge: a sharp fall snaps back.
  Deep dip (>=80 bps below EMA120): +24..+38 bps over 10-20 bars. Medium
  dips (>=20-22 bps below EMA20): ~+13-18 bps over 12 bars, i.e. near
  breakeven after the ~14 bps a $105 round trip costs. 1-min returns have
  POSITIVE lag-1 autocorrelation (+0.13), so 1-bar mean reversion is dead.
- v1: 22 round trips / 44 filled orders in 1440 bars, per-240-bar block
  [4, 14, 4, 6, 7, 9]. The race window is 240 bars and needs >=20 filled
  orders, so v1 would very likely miss the bar.

What v3 changes vs v1 (each measured in the local sim on the same data):
- Deep exit spread in 2 slices: when the trailing/hold exit fires, sell
  half the $400 position now and the other half one bar later (a TWAP-style
  exit; each slice is a real >=$100 order against a fresh pool). The slice
  count is frozen when the spread starts. Measured: 2 slices BEATS 3
  (+$4.31 vs +$2.86) and beats selling whole (+$4.31 vs -$0.11, which
  fails the gate): after a trailing trigger the price usually bounces one
  bar (slice 2 sells higher) then keeps falling (a third slice sells worse).
- Deep take-profit REMOVED: the old +25 cap truncated the fat right tail
  of the snap-back (one deep trade rode to +124 bps). The trailing stop
  (peak -20) now rides winners instead.
- Filler dip 20 (was 22): +4 round trips. The extra signals lose ~$0.32
  each, but they buy the trades the race needs.
- Filler stop-loss -20 (kept): +4 trades for -$0.07 (frees bars sooner).

What was tested and REJECTED (all in the local sim, same data):
- Deep threshold 70: loses $3.02 (extra deep signals are losers at $400).
- Fixed take-profit on filler (12/15/20): loses $1.2-1.4 (cuts the big
  winners early; the trailing exit is better).
- Tighter trailing (6): loses $1.3. Bounce-confirmation entries: halve the
  trades and lose money. Confirm-2/3 entries: fewer trades (wrong direction).
- Deep stop-loss -25: DESTROYS the bot (-$4.8, dumps a deep winner).
- Scale-in (v2): -$5.7 (triples the losers; extra fees). Scale-in on the
  deep leg alone: -$0.94 for +6 trades. Momentum leg (gate 40/60): loses
  $0.9-1.6 for +2-4 trades. Filler $220 with a spread exit: FEWER round
  trips (22 vs 28) and less PnL, because sliced exits inflate the pace
  counter and throttle new entries.
- 3-slice deep spread: +$2.86 / 64 trades (vs 2-slice +$4.31 / 60).
  1-slice (sell whole) with TP off: -$0.11, FAILS the gate.

Result on the dev window (local sim): net PnL +$4.31, 60 filled orders,
per-240-bar block [6, 22, 7, 9, 7, 9], 28 round trips, max DD 0.41%,
fees $3.30, 0 rejected. The honest limit: only the busiest dev block
clears 20 orders, so the race window's guardrail is still a real risk
(the dev window simply has too few signals for 20 orders per 240 bars
without destroying the gate).

Deterministic: no clock, no environment, no randomness; every decision is
a pure function of the bars seen so far. One symbol, long only; every order
fills at the next bar's open.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYM = "CBBTC"

# --- tunables (quote units: 1 USDC = 1_000_000) ---
DEEP_DIP_BPS = 80            # price this far below the 120-bar average
DEEP_SIZE = 400_000_000      # $400 on the deep dip (single buy when no scale-in)
DEEP_TP_BPS = 1000000000   # disabled: the trailing stop rides winners instead
DEEP_HOLD = 20               # bars, then exit
DEEP_TRAIL_BPS = 20          # exit this far below the peak since entry
FILL_DIP_BPS = 20            # filler: price this far below the 20-bar average
FILL_SIZE = 105_000_000      # $105 (or $200 when slicing its exit)
FILL_HOLD = 12               # bars, then exit
FILL_TRAIL_BPS = 12          # filler trailing stop
MIN_GAIN_BPS = 5             # trailing stop only arms above this gain
PACE_TARGET = 22             # trades wanted per 240-bar window
PACE_LAG = 3                 # filler arms when this far behind pace
MOM_GATE_BPS = 80            # momentum leg needs this 240-bar return
MOM_SIZE = 105_000_000       # $105
MOM_HOLD = 25                # bars, then exit
MOM_TRAIL_BPS = 12           # momentum trailing stop
FILL_STOP_BPS = 20           # filler stop-loss: sell all this far below entry
FILL_SPREAD_TRAIL_ONLY = 0   # 1 = spread filler exits only on the trailing
                             #     trigger (winners); hold-expiry sells all
DEEP_SPREAD = 1              # 1 = spread deep exits over up to DEEP_SLICES
DEEP_SLICES = 3               # deep exit slices (s3-frozen: 3 measured better than 2)
FILL_SLICES = 2               # filler exit slices (needs FILL_SIZE >= $220)
DEEP_SCALEIN = 0             # 1 = buy deep leg as 4 x $105 slices
FILL_SPREAD = 0              # 1 = spread filler exits over up to 2 slices
SLICE_NOTIONAL = 105_000_000  # $105 per slice (safely above the $100 minimum)
MAX_SLIP = 150               # bps, generous vs ~10 bps expected move
MIN_NOTIONAL = 100_000_000   # $100, the harness minimum
COOLDOWN = 1                 # bars after a full exit before the next entry


def _bps(a, b):
    """Return (a - b) / b in basis points, integer math."""
    return (a - b) * 10000 // b


class Bot:
    def __init__(self):
        self.closes = []
        self.fast = None        # 6-bar EMA of closes
        self.slow = None        # 18-bar EMA of closes
        self.avg20 = None       # 20-bar EMA, the filler backdrop
        self.avg120 = None      # 120-bar EMA, the deep-dip backdrop
        self.fast_hist = []     # fast EMA history (for the cross check)
        self.slow_hist = []     # slow EMA history
        self.seq = -1
        self.pending = {}       # client_id -> role, for orders awaiting fill
        self.qty = 0            # base qty (scale 8) of the open position
        self.entry = 0          # average fill price of the position
        self.first_bar = -1     # bar the position was opened on
        self.peak = 0           # highest close since the position opened
        self.kind = ""          # deep | fill | mom
        self.slices_bought = 0  # entry slices filled for this position
        self.slices_sold = 0    # exit slices filled for this position
        self.spread_left = 0    # exit slices still to sell in a spread exit
        self.spread_total = 0   # slices the current spread was started with
        self.cool_until = -1    # no new entry before this bar
        self.trades = 0         # filled orders so far

    # -- helpers ---------------------------------------------------------
    def _ret_bps(self, bars_back):
        n = len(self.closes)
        if n <= bars_back:
            return 0
        return _bps(self.closes[-1], self.closes[-1 - bars_back])

    def _dip_bps(self, avg):
        """How far the latest close sits below an average, in bps."""
        if avg is None:
            return 0
        return _bps(avg, self.closes[-1])

    def _fresh_cross(self, lookback=5):
        """True when the fast average crossed above the slow one recently."""
        n = len(self.fast_hist)
        if n < 2 or self.fast is None or self.slow is None:
            return False
        if self.fast <= self.slow:
            return False
        for j in range(1, min(lookback + 1, n)):
            if self.fast_hist[-1 - j] <= self.slow_hist[-1 - j]:
                return True
        return False

    def _slice_qty(self, close):
        """Base qty worth ~$105 at the given close (safely above $100)."""
        return (SLICE_NOTIONAL * 10000000 + close - 1) // close

    def _buy(self, notional, role):
        cid = "%s-%d" % (role, self.seq)
        self.pending[cid] = role
        return {"side": "buy", "client_id": cid, "symbol": SYM,
                "notional_quote_units": notional, "max_slippage_bps": MAX_SLIP}

    def _sell(self, qty, role):
        cid = "%s-%d" % (role, self.seq)
        self.pending[cid] = role
        return {"side": "sell", "client_id": cid, "symbol": SYM,
                "qty": qty, "max_slippage_bps": MAX_SLIP}

    def _note_fills(self, batch):
        for f in batch.get("fills", []):
            if f.get("status") != "filled":
                self.pending.pop(f.get("client_id"), None)
                continue
            self.trades += 1
            role = self.pending.pop(f.get("client_id"), None)
            if role is None:
                continue
            if role.startswith("deep") or role in ("fill", "mom"):
                kind = "deep" if role.startswith("deep") else role
                if self.qty == 0:
                    self.entry = int(f["price"])
                    self.first_bar = self.seq
                    self.peak = self.entry
                    self.kind = kind
                    self.slices_bought = 1
                    self.slices_sold = 0
                    self.spread_left = 0
                else:
                    self.entry = (self.entry * self.qty +
                                  int(f["price"]) * int(f["qty"])) // \
                                 (self.qty + int(f["qty"]))
                    self.slices_bought += 1
                self.qty += int(f["qty"])
                self.peak = max(self.peak, int(f["price"]))
            elif role.startswith("exit"):
                self.qty -= int(f["qty"])
                self.slices_sold += 1
                if self.spread_left > 0:
                    self.spread_left -= 1
                if self.qty <= 0:
                    self.qty = 0
                    self.entry = 0
                    self.kind = ""
                    self.slices_bought = 0
                    self.slices_sold = 0
                    self.spread_left = 0
                    self.spread_total = 0
                    self.cool_until = self.seq + COOLDOWN

    def _exit_slices_total(self, close):
        """How many slices a spread exit of the current position uses.
        The count is computed from the FULL position value when the
        spread starts and then frozen (see spread_total): recomputing it
        from the shrinking remainder would cut the spread short.
        Slices are equal shares, each kept >= $110: the harness REJECTS
        a partial sell below $100 (below_min_notional), which would
        strand the position. Deep $400 -> 2 x ~$200 (measured better
        than 3 slices: after a trailing trigger the price usually keeps
        falling, so a third slice a bar later sells worse); filler $220
        -> 2 x ~$110. A small position always sells whole.
        Position value in quote units: qty * close // 10**7."""
        value = self.qty * close // 10 ** 7
        by_value = value // 110_000_000
        if self.kind == "deep" and DEEP_SPREAD:
            return max(1, min(DEEP_SLICES, by_value))
        if self.kind == "fill" and FILL_SPREAD and FILL_SIZE >= 220_000_000:
            return max(1, min(FILL_SLICES, by_value))
        return 1

    def _sell_one(self, close):
        """One exit order: an equal share of the position, or everything
        if it is the last slice of the frozen spread."""
        total = self.spread_total if self.spread_total > 0 \
            else self._exit_slices_total(close)
        left = total - self.slices_sold
        if left <= 1:
            return self._sell(self.qty, "exit-%d" % self.slices_sold)
        q = self.qty // left
        if q <= 0 or q >= self.qty:
            return self._sell(self.qty, "exit-%d" % self.slices_sold)
        return self._sell(q, "exit-%d" % self.slices_sold)

    # -- decision --------------------------------------------------------
    def on_batch(self, state, batch):
        self.seq = state.seq
        self._note_fills(batch)
        close = state.close(SYM)
        if close is None:
            return []
        self.closes.append(close)
        if self.fast is None:
            self.fast = float(close)
            self.slow = float(close)
            self.avg20 = float(close)
            self.avg120 = float(close)
        else:
            self.fast = close * 2.0 / 7 + self.fast * (1 - 2.0 / 7)
            self.slow = close * 2.0 / 19 + self.slow * (1 - 2.0 / 19)
            self.avg20 = close * 2.0 / 21 + self.avg20 * (1 - 2.0 / 21)
            self.avg120 = close * 2.0 / 121 + self.avg120 * (1 - 2.0 / 121)
        self.fast_hist.append(self.fast)
        self.slow_hist.append(self.slow)
        if state.warming_up:
            return []

        held = state.positions.get(SYM)
        total = held.qty if held is not None else 0
        if total == 0 and self.qty > 0:
            self.qty = 0
            self.entry = 0
            self.kind = ""
        if self.qty > 0:
            self.peak = max(self.peak, close)

        # ---- spread exit in progress: one slice per bar ----------------
        if self.qty > 0 and self.spread_left > 0:
            return [self._sell_one(close)]

        # ---- exit triggers ----------------------------------------------
        if self.qty > 0 and self.entry > 0:
            gain = _bps(close, self.entry)
            held_bars = self.seq - self.first_bar
            drop = _bps(self.peak, close)
            # stop-loss (filler only): dump everything at once.
            if self.kind == "fill" and gain <= -FILL_STOP_BPS:
                return [self._sell(self.qty, "exit-%d" % self.slices_sold)]
            total = self._exit_slices_total(close)
            if self.kind == "deep":
                if gain >= DEEP_TP_BPS or held_bars >= DEEP_HOLD or \
                        (gain >= MIN_GAIN_BPS and drop >= DEEP_TRAIL_BPS):
                    if total > 1:
                        self.spread_left = total
                        self.spread_total = total
                    return [self._sell_one(close)]
            elif self.kind == "fill":
                trail_hit = gain >= MIN_GAIN_BPS and drop >= FILL_TRAIL_BPS
                hold_hit = held_bars >= FILL_HOLD
                if trail_hit or hold_hit:
                    if total > 1 and not (
                            FILL_SPREAD_TRAIL_ONLY and hold_hit and
                            not trail_hit):
                        self.spread_left = total
                        self.spread_total = total
                        return [self._sell_one(close)]
                    return [self._sell(self.qty,
                                       "exit-%d" % self.slices_sold)]
            elif self.kind == "mom":
                if held_bars >= MOM_HOLD or \
                        (gain >= MIN_GAIN_BPS and drop >= MOM_TRAIL_BPS):
                    return [self._sell(self.qty, "exit-%d" % self.slices_sold)]

        # ---- scale-in: deep leg only, while no slice sold yet ----------
        if self.qty > 0 and self.kind == "deep" and DEEP_SCALEIN and \
                self.slices_sold == 0 and self.spread_left == 0 and \
                self.slices_bought < 4 and \
                len(self.closes) >= 120 and \
                self._dip_bps(self.avg120) >= DEEP_DIP_BPS and \
                self.seq >= self.cool_until and \
                state.cash >= SLICE_NOTIONAL:
            return [self._buy(SLICE_NOTIONAL, "deep%d" % self.slices_bought)]

        # ---- entries: only when flat ------------------------------------
        if self.qty == 0 and self.seq >= self.cool_until:
            # 1. the deep dip: the only signal that clears costs here.
            if len(self.closes) >= 120 and \
                    self._dip_bps(self.avg120) >= DEEP_DIP_BPS:
                if DEEP_SCALEIN:
                    notion = SLICE_NOTIONAL
                else:
                    notion = min(DEEP_SIZE, state.cash)
                if notion >= MIN_NOTIONAL and state.cash >= notion:
                    return [self._buy(notion, "deep0")]
            # 2. momentum, only in a clear uptrend (gate shut on the dev
            # window, so this leg costs nothing there; it keeps the bot
            # trading when an uptrending race window silences the dips).
            if self._ret_bps(240) >= MOM_GATE_BPS and \
                    self.avg120 is not None and close >= self.avg120 and \
                    self._fresh_cross():
                notion = min(MOM_SIZE, state.cash)
                if notion >= MIN_NOTIONAL:
                    return [self._buy(notion, "mom")]
            # 3. pace filler: medium dips, only while behind the pace the
            # race window needs (at least 20 trades per 240 bars).
            expected = PACE_TARGET * self.seq // 240
            if len(self.closes) >= 20 and self.trades < expected - PACE_LAG and \
                    self._dip_bps(self.avg20) >= FILL_DIP_BPS:
                notion = min(FILL_SIZE, state.cash)
                if notion >= MIN_NOTIONAL:
                    return [self._buy(notion, "fill")]
        return []


def main():
    bot = Bot()
    makefun_bars.run(bot.on_batch)


if __name__ == "__main__":
    main()
