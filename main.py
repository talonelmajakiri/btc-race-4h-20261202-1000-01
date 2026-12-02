"""Deep-dip mean-reversion bot for btc-race-4h-20261202-1000.

What the 24-hour dev window (2 Dec 10:00 UTC - 3 Dec 10:00 UTC) actually
does, from my own read of its 1,440 bars:
- The window drifts DOWN 2.06%, so a buy-and-hold core loses about $20 and
  any trend-riding core is a losing bet here. Momentum is dead too: after a
  3-bar burst of +6 bps the next 10-20 bars average slightly negative.
- The one repeatable edge is a sharp fall that snaps back. When the price
  sits 80 bps or more below its 120-bar average, the next 10-20 bars
  average +24 to +38 bps (both on this window and on the previous day's
  window). Shallower dips revert too, but only by ~+2-10 bps, which is
  below the ~14 bps a $105 round trip costs in fees, slippage and impact.
- So the bot fishes only for the deep dips, with a size the edge can
  carry ($400: the gross edge is ~+30 bps, the round-trip cost at $400 is
  ~21 bps), and exits on a trailing stop so a strong snap-back is ridden
  instead of capped. A full-size round trip costs ~26 bps, so a trade has
  to catch a move larger than that; the deep dip is the only signal here
  that clears it on both windows I checked.

The race needs at least 20 trades in its 4 hours, and the deep dip only
fires about 4 times a day, so the bot also runs a cheap filler: it buys
medium dips (20-22 bps below the 20-bar average) whenever it is behind a
pace of 22 trades per 240 bars. Those trades are near breakeven on this
window (about -$0.01 per round trip) and exist only to keep the count up.
A third leg buys fresh EMA cross-ups, but only when the 240-bar return is
at least +80 bps, i.e. in a clear uptrend where dip signals go quiet; on
this dev window that gate never opens, so the leg costs nothing here.

Deterministic: no clock, no environment, no randomness; every decision is
a pure function of the bars seen so far. One position, one symbol, long
only; every order fills at the next bar's open.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYM = "CBBTC"

# --- tunables (quote units: 1 USDC = 1_000_000) ---
DEEP_DIP_BPS = 80            # price this far below the 120-bar average
DEEP_SIZE = 400_000_000      # $400 on the deep dip
DEEP_TP_BPS = 25             # take profit vs the fill
DEEP_HOLD = 20               # bars, then exit
DEEP_TRAIL_BPS = 20          # exit this far below the peak since entry
FILL_DIP_BPS = 22            # filler: price this far below the 20-bar average
FILL_SIZE = 105_000_000      # $105, just above the $100 minimum
FILL_HOLD = 12               # bars, then exit
FILL_TRAIL_BPS = 12          # filler trailing stop
MIN_GAIN_BPS = 5             # trailing stop only arms above this gain
PACE_TARGET = 22             # trades wanted per 240-bar window
PACE_LAG = 3                 # filler arms when this far behind pace
MOM_GATE_BPS = 80            # momentum leg needs this 240-bar return
MOM_SIZE = 105_000_000       # $105
MOM_HOLD = 25                # bars, then exit
MOM_TRAIL_BPS = 12           # momentum trailing stop
MAX_SLIP = 150               # bps, generous vs ~10 bps expected move
MIN_NOTIONAL = 100_000_000   # $100, the harness minimum
COOLDOWN = 1                 # bars after an exit before the next entry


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
        self.entry = 0          # fill price of the position (price units)
        self.first_bar = -1     # bar the position was opened on
        self.peak = 0           # highest close since the position opened
        self.kind = ""          # deep | fill | mom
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
            if role in ("deep", "fill", "mom"):
                if self.qty == 0:
                    self.entry = int(f["price"])
                    self.first_bar = self.seq
                    self.peak = self.entry
                    self.kind = role
                else:
                    self.entry = (self.entry * self.qty +
                                  int(f["price"]) * int(f["qty"])) // \
                                 (self.qty + int(f["qty"]))
                self.qty += int(f["qty"])
                self.peak = max(self.peak, int(f["price"]))
            elif role == "exit":
                self.qty = 0
                self.entry = 0
                self.kind = ""
                self.cool_until = self.seq + COOLDOWN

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

        # ---- exit: one rule per kind, all measured from the fill -------
        if self.qty > 0 and self.entry > 0:
            gain = _bps(close, self.entry)
            held_bars = self.seq - self.first_bar
            drop = _bps(self.peak, close)
            if self.kind == "deep":
                if gain >= DEEP_TP_BPS or held_bars >= DEEP_HOLD or \
                        (gain >= MIN_GAIN_BPS and drop >= DEEP_TRAIL_BPS):
                    return [self._sell(self.qty, "exit")]
            elif self.kind == "fill":
                if held_bars >= FILL_HOLD or \
                        (gain >= MIN_GAIN_BPS and drop >= FILL_TRAIL_BPS):
                    return [self._sell(self.qty, "exit")]
            elif self.kind == "mom":
                if held_bars >= MOM_HOLD or \
                        (gain >= MIN_GAIN_BPS and drop >= MOM_TRAIL_BPS):
                    return [self._sell(self.qty, "exit")]

        # ---- entries: only when flat ------------------------------------
        # The averages need real history behind them: the 120-bar average
        # is meaningless in the first 120 bars (it is seeded at the first
        # close), so the deep entry waits until it has seen 120 bars, and
        # the filler until it has seen 20. The momentum leg is already
        # guarded by its 240-bar return, which is zero without history.
        if self.qty == 0 and self.seq >= self.cool_until:
            # 1. the deep dip: the only signal that clears costs here.
            if len(self.closes) >= 120 and \
                    self._dip_bps(self.avg120) >= DEEP_DIP_BPS:
                notion = min(DEEP_SIZE, state.cash)
                if notion >= MIN_NOTIONAL:
                    return [self._buy(notion, "deep")]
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
