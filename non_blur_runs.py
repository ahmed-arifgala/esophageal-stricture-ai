"""
Non-blurry stable runs for the AI Stricture pipeline.

Takes the stable runs (stability.py) and the blur gate's per-frame result
(preprocessing.py) and returns the runs that go on to labelling and measurement,
each with only its sharp frames. All decisions and reasoning are in Decision_Log.md:
    Decision 18  blur threshold computed on all kept frames; run frames judged by it
    Decision 19  runs are built before any blurry frame is removed
    Decision 21  blur rule for runs + blur fallback for videos with fewer than 5 runs
    Decision 22  stability ladder for videos with no usable runs

Every frame number in this module is an ORIGINAL frame number of the video file
(Decision 14).
"""


from stability import stable_runs


# ---------------------------------------------------------------------------
# Finalized parameters (see Decision_Log.md)
# ---------------------------------------------------------------------------
MAX_BLURRY = 0.30     # drop a run if MORE than 30% of its frames are blurry; exactly 30% is kept (Decision 21)
MIN_RUNS = 5          # blur fallback triggers if a video has fewer runs than this (Decision 21);
                      # it needs min_sharp_for(L) sharp frames per run (5 for L = 6)
LADDER = [(12, 5), (12, 4), (14, 4)]
                      # (T, L) steps of the stability fallback, tried in order (Decision 22)


# ---------------------------------------------------------------------------
# Blur rule for runs (Decision 21)
# ---------------------------------------------------------------------------

def apply_blur_rule(sr, blur, max_blurry=MAX_BLURRY):
    """
    Main blur rule for runs (Decision 21).

    sr    stable runs (run_stability); each run's "frames" = all its frames
    blur  blur gate result (blur_gate); blur["frames"] = the frames that pass the gate,
          threshold computed on all kept frames (Decision 18)

    A run is dropped if MORE than `max_blurry` of its frames are blurry (not in
    blur["frames"]); exactly 30% is kept. A frame without a blur score is not in
    blur["frames"], so it counts as blurry.

    Returns (kept, dropped): lists of small entries, one per run -- the full run is in
    sr["runs"][run_id]:
        run_id        the run in sr["runs"]
        sharp_frames  its frames that pass the blur gate -- the ones used from here on
        n_frames      number of frames in the run
        n_sharp       number of sharp frames
        blurry_frac   share of blurry frames
        origin        (kept)    "main rule"
        reason        (dropped) e.g. "64% blurry (more than 30%)"
    """

    sharp_set = set(blur["frames"])                 # frames that passed the blur gate
    kept, dropped = [], []

    for run in sr["runs"]:
        sharp = [f for f in run["frames"] if f in sharp_set]
        n_frames = run["length"]
        n_blurry = n_frames - len(sharp)
        entry = {
            "run_id": run["run_id"],
            "sharp_frames": sharp,
            "n_frames": n_frames,
            "n_sharp": len(sharp),
            "blurry_frac": round(n_blurry / n_frames, 3),
        }

        if n_blurry > max_blurry * n_frames + 1e-9:          # strictly more than 30%
            entry["reason"] = f"{n_blurry / n_frames:.0%} blurry (more than {max_blurry:.0%})"
            dropped.append(entry)
        else:
            entry["origin"] = "main rule"
            kept.append(entry)

    return kept, dropped



def blur_fallback(kept, dropped, min_sharp, min_runs=MIN_RUNS):
    """
    Blur fallback (Decision 21). Called only when fewer than `min_runs` runs were kept
    (see blur_rule_with_fallback).

    Goes through the dropped runs from most to fewest sharp frames and brings each one
    back with only its sharp frames, whatever its blurry percentage, if it has at least
    `min_sharp` sharp frames. Pass min_sharp_for(L), with L the min length the runs were
    built with, so the fallback is never stricter than the main rule. Stops when
    `min_runs` runs are kept.

    kept, dropped   the two lists from apply_blur_rule

    Returns (kept, dropped) again, both sorted by run_id:
        rescued runs are moved to kept, with origin = "blur fallback (was ... blurry ...)"
        the rest stay in dropped, unchanged
    """

    kept, still_dropped = list(kept), []
    for e in sorted(dropped, key=lambda e: e["n_sharp"], reverse=True):   # most sharp frames first
        if len(kept) < min_runs and e["n_sharp"] >= min_sharp:
            rescued = {k: v for k, v in e.items() if k != "reason"}
            rescued["origin"] = f"blur fallback (was {e['reason']})"
            kept.append(rescued)
        else:
            still_dropped.append(e)

    kept.sort(key=lambda e: e["run_id"])
    still_dropped.sort(key=lambda e: e["run_id"])
    return kept, still_dropped


def min_sharp_for(L, max_blurry=MAX_BLURRY):
    """Fewest sharp frames a run kept by the main rule can have, for runs built with
    min length L: L - floor(max_blurry * L). 5 for L = 6, 4 for L = 5, 3 for L = 4.
    The blur fallback uses this, so it is never stricter than the main rule (Decision 21)."""
    return L - int(max_blurry * L)


def blur_rule_with_fallback(sr, blur, min_runs=MIN_RUNS):
    """The complete blur rule for one set of runs (Decision 21): the main rule, and the
    blur fallback only if fewer than `min_runs` runs were kept, with the sharp-frame
    minimum computed from the L the runs were built with.
    Returns (kept, dropped) as apply_blur_rule / blur_fallback do."""
    kept, dropped = apply_blur_rule(sr, blur)
    if len(kept) < min_runs:
        kept, dropped = blur_fallback(kept, dropped, min_sharp=min_sharp_for(sr["params"]["L"]),
                                      min_runs=min_runs)
    return kept, dropped

# ---------------------------------------------------------------------------
# Stability ladder (Decision 22)
# ---------------------------------------------------------------------------

def stability_ladder(oob_result, hashes, blur, ladder=LADDER):
    """
    Stability fallback (Decision 22): only used when a video has no usable runs after
    stability (T = 12, L = 6) and the blur rule with its fallback.

    For each (T, L) in `ladder`, in order: rebuild the runs from the same hashes (no video
    reading), apply the blur rule with its fallback, and stop at the first step with at
    least one usable run.

    oob_result   out-of-body result (the kept segments the runs are built on)
    hashes       {frame: hash} of every kept frame (sr["hashes"] from run_stability)
    blur         blur gate result

    Returns (sr, kept, dropped, used):
        sr       the runs rebuilt at the step that worked (or at the last step)
        kept     its usable runs, each origin marked "ladder T=.., L=..: ..."; [] if none
        dropped  its dropped runs
        used     (T, L) of the step that worked, or None if the ladder ran out
    """
    for T, L in ladder:
        sr = stable_runs(oob_result, hashes, T=T, L=L)
        sr["hashes"] = hashes 
        kept, dropped = blur_rule_with_fallback(sr, blur)
        if kept:
            for e in kept:
                e["origin"] = f"ladder T={T}, L={L}: {e['origin']}"
            return sr, kept, dropped, (T, L)
    return sr, [], dropped, None



# ---------------------------------------------------------------------------
# The whole step for one video
# ---------------------------------------------------------------------------

def get_non_blur_runs(oob_result, sr, blur, min_runs=MIN_RUNS):
    """
    Non-blurry runs for one video (Decisions 18, 19, 21, 22).

    1. Blur rule with its fallback on the stable runs (blur_rule_with_fallback).
    2. If that leaves no usable run: stability ladder (stability_ladder).
    3. If the ladder runs out too: no usable runs -- the video is handed on with that
       status (end-of-pipeline guarantee, Decision_to_make.md entry 4, not built yet).

    oob_result   out-of-body result (needed by the ladder to rebuild runs)
    sr           stable runs from run_stability (with sr["hashes"])
    blur         blur gate result

    Returns a dict:
        video_path, fps, step
        status       "ok"                              at least min_runs runs, all from the main rule
                     "only N runs (blur fallback ...)" fewer than min_runs, nothing to rescue
                     "blur fallback used"              some runs rescued by the blur fallback
                     "rescued by ladder (T=.., L=..)"  runs only after loosening T / L
                     "no usable runs"                  nothing usable, even after the ladder
                     "no kept frames"                  nothing was kept by the out-of-body stage
        params       {T, L (of the runs used), max_blurry, min_runs, min_sharp, ladder_step}
        runs         usable runs: entries from apply_blur_rule (run_id, sharp_frames, n_frames,
                     n_sharp, blurry_frac, origin); the full run is stable_runs["runs"][run_id]
        dropped      dropped runs: same entries with reason
        stable_runs  the stable runs the entries refer to (the ladder step's if it was used)
    """
    if sr is None:
        return {"video_path": oob_result["video_path"] if oob_result else None,
                "fps": None, "step": None, "status": "no kept frames",
                "params": None, "runs": [], "dropped": [], "stable_runs": None}

    kept, dropped = blur_rule_with_fallback(sr, blur, min_runs=min_runs)
    ladder_step = None

    if kept:
        if any(e["origin"] != "main rule" for e in kept):
            status = "blur fallback used"
        elif len(kept) < min_runs:
            status = f"only {len(kept)} runs (blur fallback found nothing to rescue)"
        else:
            status = "ok"
    else:
        l_sr, l_kept, l_dropped, ladder_step = stability_ladder(oob_result, sr["hashes"], blur)
        if ladder_step is not None:
            kept, dropped, sr = l_kept, l_dropped, l_sr
            status = f"rescued by ladder (T={ladder_step[0]}, L={ladder_step[1]})"
        else:
            status = "no usable runs"

    T, L = sr["params"]["T"], sr["params"]["L"]

    result = {
        "video_path": sr["video_path"], 
        "fps": sr["fps"], 
        "step": sr["step"],
        "status": status,
        "params": {"T": T, "L": L, "max_blurry": MAX_BLURRY, "min_runs": min_runs,
                   "min_sharp": min_sharp_for(L), "ladder_step": ladder_step},
        "runs": kept, 
        "dropped": dropped, 
        "stable_runs": sr,
    }
    print(f"Non-blurry runs: {len(kept)} usable ({sum(e['n_sharp'] for e in kept)} sharp frames), "
          f"{len(dropped)} dropped | status: {status}")

    return result