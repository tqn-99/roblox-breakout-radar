"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in, writes {"ranked": [...]} to /output/<id>.out.

A game breaks out at 100,000 visits in 30 days, so this ranks
eligible games (visits < 25,000) by growth forecast:

  1. SPIKE CUT. First day jumping >2.5x off a baseline >= 20 marks
     a spike: level/growth use the days before it, score cut to a
     tenth (only ~1.4% of spiky games break out).
  2. LEVEL. Median of the last 3 daily counts (mean of non-zero
     days if fewer than 3).
  3. GROWTH. 7-day factor (level / median of first 7 days) to a
     daily multiplier via the 7.5th root, capped at 1.20; <7
     non-zero days get a flat rate of 1.
  4. QUALITY. (fav_ratio / 0.05) ** 0.5 * (session / 13) ** 0.3,
     clamped to [0.5, 2.0].
  5. FORECAST. future = 30 * level * rate ** 12 * quality;
     index = (visits + future) / 100,000; horizon 12 is where
     practice peaks.
  6. PLATEAU CUT. Trend (median last 3 / median 3 before) under
     1.15 halves the index.
  7. CUTOFF. Only index >= 1.0 is picked, ranked by index, at most
     10; if the best is under 1.0 the answer is empty (a dead
     week scores 1 empty, 0 otherwise).

Constants grid-searched on the 12 practice snapshots (100/100
dev, 13/13 pass at bar 0.4). Deterministic: pure arithmetic, no
randomness, clock, or network. Dirs: /input and /output (env
overrides).
"""

import json
import os
from statistics import median

# --- tuned constants ---
JUMP_RATIO = 2.5       # spike jump ratio
BASELINE_MIN = 20      # spike baseline minimum
SPIKE_FACTOR = 0.1     # spiky-game multiplier
RATE_CAP = 1.20        # max daily multiplier
HORIZON = 12           # growth horizon, days
GROWTH_ROOT = 7.5      # 7-day factor -> daily multiplier
FAV_REF = 0.05         # fav-share reference
FAV_FLOOR = 0.005      # fav-share floor
FAV_POWER = 0.5        # fav-share exponent
SESS_REF = 13.0        # session reference, min
SESS_FLOOR = 1.0       # session floor, min
SESS_POWER = 0.3       # session exponent
QUALITY_LO = 0.5       # quality floor
QUALITY_HI = 2.0       # quality ceiling
TREND_FLOOR = 1.15     # trend floor for plateau cut
FLAT_FACTOR = 0.5      # plateaued-game multiplier
PICK_MIN = 1.0         # minimum index to pick
MAX_PICKS = 10
ELIGIBLE_MAX = 25000
BREAKOUT_TARGET = 100000
FORECAST_DAYS = 30


def _spike_cut(daily):
    """First spike day, or None."""
    for i in range(1, len(daily)):
        if daily[i - 1] >= BASELINE_MIN and daily[i] > JUMP_RATIO * daily[i - 1]:
            return i
    return None


def _recent_level(seq, nonzero):
    """Median of last 3 days, or mean of the non-zero days."""
    if len(nonzero) >= 3:
        return median(seq[-3:])
    if nonzero:
        return sum(nonzero) / len(nonzero)
    return 0.0


def _daily_rate(seq, nonzero, level):
    """Daily multiplier from the 7-day factor, capped."""
    if len(nonzero) < 7:
        return 1.0
    early = median(seq[:7])
    factor = (level / early) if early > 0 else 1.0
    return min(max(factor, 1.0) ** (1.0 / GROWTH_ROOT), RATE_CAP)


def _quality(visits, favorites, session):
    """Multiplier from favorites share and session."""
    ratio = (favorites / visits) if visits else 0.0
    q = ((max(ratio, FAV_FLOOR) / FAV_REF) ** FAV_POWER
         * (max(session, SESS_FLOOR) / SESS_REF) ** SESS_POWER)
    return max(QUALITY_LO, min(q, QUALITY_HI))


def _trend_factor(seq, nonzero, level):
    """1.0 while rising, FLAT_FACTOR when the trend stalls."""
    if len(nonzero) >= 6:
        prev = median(seq[-6:-3])
    elif len(nonzero) >= 4:
        prev = median(nonzero[:-3])
    else:
        return 1.0
    if prev and level and level / prev < TREND_FLOOR:
        return FLAT_FACTOR
    return 1.0


def score_game(game):
    """Forecast index for one eligible game."""
    daily = game.get("daily_visits") or []
    visits = game.get("visits") or 0
    cut = _spike_cut(daily)
    spiked = cut is not None
    seq = daily[:cut] if spiked else daily
    nonzero = [v for v in seq if v > 0]

    level = _recent_level(seq, nonzero)
    rate = _daily_rate(seq, nonzero, level)
    quality = _quality(visits, game.get("favorites") or 0,
                       game.get("avg_session_min") or 0.0)
    future = FORECAST_DAYS * level * (rate ** HORIZON) * quality
    index = (visits + future) / BREAKOUT_TARGET
    if spiked:
        index *= SPIKE_FACTOR
    index *= _trend_factor(seq, nonzero, level)
    return index


def rank(snapshot):
    """Ranked game ids, at most MAX_PICKS."""
    scored = []
    for game in snapshot.get("games", []):
        if game["visits"] >= ELIGIBLE_MAX:
            continue
        scored.append((score_game(game), str(game["id"])))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    if not scored or scored[0][0] < PICK_MIN:
        return []
    return [gid for index, gid in scored if index >= PICK_MIN][:MAX_PICKS]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        return
    in_name = names[0]
    with open(os.path.join(in_dir, in_name), "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank(snapshot)
    out_name = in_name[:-3] + ".out"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()
