"""
Stable runs for the AI Stricture pipeline (dHash).

Finds stretches where the scope is held still on the same view ("stable runs"), on the
frames kept by the out-of-body detector (preprocessing.py). All decisions and reasoning
are in Decision_Log.md:
    Decision 14  every video analysed at 25 fps timing, original frame numbers kept
    Decision 15  dHash computed on the inner rectangle (x 213-1136, full height)
    Decision 16  64-bit dHash, Hamming distance to the run's anchor frame
    Decision 17  dHash (not SSIM) for building runs
    Decision 19  runs are built on all kept frames, before any blurry frame is removed
    Decision 20  T = 12 bits, L = 6 analysed frames

The blur rule for runs and the fallbacks (Decisions 18, 21, 22) are in non_blur_runs.py.

Import into notebooks / the pipeline with:
    from stability import (
        inner_rectangle, dhash64, hamming, hash_hex, hash_kept_frames,
        stable_runs, run_stability,
        print_runs, break_distances, plot_distances, filmstrip, filmstrip_runs, summarize_runs
    )

Typical use:
    from preprocessing import run_out_of_body_detector_pipeline
    from stability import run_stability
    oob = run_out_of_body_detector_pipeline(video_path)
    sr = run_stability(oob)                       # stable runs on the kept frames

Every frame number in this module is an ORIGINAL frame number of the video file
(Decision 14). Kept segments are read through their `frames` field, never start/end.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

from preprocessing import crop_frame, MASK_TOP_X


# ---------------------------------------------------------------------------
# Finalized parameters (see Decision_Log.md)
# ---------------------------------------------------------------------------
T_BITS = 12        # max Hamming distance (bits of 64) to the run's anchor (Decision 20)
L_FRAMES = 6       # min run length in analysed frames = 0.24 s at 25 fps timing (Decision 20)

# ---------------------------------------------------------------------------
# dHash (Decisions 15-16)
# ---------------------------------------------------------------------------

def inner_rectangle(frame, x_range=MASK_TOP_X):
    """Largest rectangle inside the octagon mask (Decision 15): full frame -> crop_frame
    (1350 x 1080) -> columns x 213-1136 (inclusive), all rows. 924 wide x 1080 high,
    no black corners."""
    x0, x1 = x_range
    return crop_frame(frame)[:, x0:x1 + 1]


def dhash64(frame, x_range=MASK_TOP_X):
    """64-bit difference hash (dHash, Ling et al. 2021) of one video frame (Decision 16).

    inner_rectangle -> grayscale -> shrink to 9 wide x 8 high (INTER_AREA) -> in each row,
    bit = 1 if a pixel is brighter than its left neighbour. 8 x 8 = 64 bits.
    Returns the hash as a Python int."""
    g = cv2.cvtColor(inner_rectangle(frame, x_range), cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)  # 9 wide, 8 high
    bits = small[:, 1:] > small[:, :-1]                          # 8 x 8 booleans
    return int.from_bytes(np.packbits(bits.flatten()).tobytes(), "big")


def hamming(h1, h2):
    """Number of differing bits between two hashes (0 = identical, 64 = all differ)."""
    return (h1 ^ h2).bit_count()


def hash_hex(h):
    """Hash as a 16-character hex string, for printing and storing."""
    return f"{h:016x}"


def hash_kept_frames(oob_result):
    """
    64-bit dHash of every frame kept by the out-of-body detector.

    Reads the video once from the start. Kept frames are decoded and hashed;
    all other frames are only grabbed (skipped without building the image).
    Frame numbers are the original ones (from the segments' "frames", Decision 14).

    Returns {original frame number: hash (int)}, in video order.
    """
    wanted = set(f for s in oob_result["kept"] for f in s["frames"])
    hashes = {}
    cap = cv2.VideoCapture(oob_result["video_path"])
    i = 0                                         # original frame number

    while len(hashes) < len(wanted):
        if not cap.grab():                        # move to the next frame; stop at the end
            break
        if i in wanted:
            ret, frame = cap.retrieve()
            if ret:
                hashes[i] = dhash64(frame)
            else:                                 # skip only this frame, keep reading the rest
                print(f"  warning: kept frame {i} could not be decoded -- no hash")
        i += 1
    cap.release()

    if len(hashes) < len(wanted):
        print(f"  warning: only {len(hashes)} of {len(wanted)} kept frames could be read")
    return hashes


# ---------------------------------------------------------------------------
# Stable runs (Decisions 16-17)
# ---------------------------------------------------------------------------

def stable_runs(oob_result, hashes, T=T_BITS, L=L_FRAMES):
    """
    Anchor-based stable runs on the kept frames.

    Inside each kept segment, in video order: the first frame is the anchor; the next frames
    join the run while their Hamming distance to the anchor is <= T. The first frame that
    exceeds T ends the stretch and becomes the anchor of the next one. A stretch is kept as
    a run only if it has at least L frames. Runs never cross a gap between kept segments.

    Returns a dict:
        video_path, fps, step
        params   {method, T, L, hash, rect_x}
        runs     kept runs (>= L frames): {run_id, segment (first, last frame of its kept
                 segment), anchor, frames, dists (distance of each frame to the anchor),
                 first_frame, last_frame, length (frames), duration_s,
                 end_frame / end_dist (frame that ended the run and its distance to this
                 anchor; None if the kept segment ended)}
        dropped  stretches shorter than L, same fields without run_id
        frames   {frame: {hash (hex), run_id (None if not in a kept run), anchor,
                 dist_to_anchor, prev (previous analysed frame of the same kept segment,
                 or None), dist_to_prev}}
    All frame numbers are original frame numbers (Decision 14).
    """
    fps, step = oob_result["fps"], oob_result["step"]
    runs, dropped, frames = [], [], {}

    def close(candidate, anchor, seg, end_frame=None, end_dist=None):
        if not candidate:
            return
        item = {
            "segment": seg, "anchor": anchor, "frames": candidate,
            "dists": [frames[f]["dist_to_anchor"] for f in candidate],
            "first_frame": candidate[0], "last_frame": candidate[-1],
            "length": len(candidate), "duration_s": round(len(candidate) * step / fps, 2),
            "end_frame": end_frame, "end_dist": end_dist,
        }
        if len(candidate) >= L:
            item = {"run_id": len(runs), **item}
            runs.append(item)
            for f in candidate:
                frames[f]["run_id"] = item["run_id"]
        else:
            dropped.append(item)

    for s in oob_result["kept"]:
        seg = (s["first_frame"], s["last_frame"])
        anchor, candidate, prev = None, [], None
        for f in s["frames"]:
            if f not in hashes:                   # frame could not be read: treat it as a break,
                close(candidate, anchor, seg)     # so no run bridges the gap (Decision 19)
                anchor, candidate, prev = None, [], None
                continue
            if anchor is not None:
                d = hamming(hashes[f], hashes[anchor])
                if d > T:
                    close(candidate, anchor, seg, end_frame=f, end_dist=d)   # stretch ends before f
                    anchor, candidate = None, []
            if anchor is None:
                anchor = f                                        # f starts a new stretch
            candidate.append(f)
            frames[f] = {"hash": hash_hex(hashes[f]), "run_id": None, "anchor": anchor,
                         "dist_to_anchor": hamming(hashes[f], hashes[anchor]),
                         "prev": prev,
                         "dist_to_prev": None if prev is None else hamming(hashes[f], hashes[prev])}
            prev = f
        close(candidate, anchor, seg)                              # end of the kept segment

    return {
        "video_path": oob_result["video_path"], "fps": fps, "step": step,
        "params": {"method": "dhash64", "T": T, "L": L, "hash": "dhash64 9x8", "rect_x": MASK_TOP_X},
        "runs": runs, "dropped": dropped, "frames": frames,
    }


def run_stability(oob_result, T=T_BITS, L=L_FRAMES):
    """Stability stage for one video: hash every kept frame, then build the stable runs.
    Takes the out-of-body result and returns the stable_runs dict, plus:
        hashes   {original frame number: hash (int)} of every kept frame -- kept so that
                 runs can be rebuilt with other T / L (stability ladder, Decision 22)
                 without reading the video again
    Returns None if nothing was kept."""
    if oob_result is None or not oob_result["kept"]:
        print("Stability: no kept frames -- no runs.")
        return None
    hashes = hash_kept_frames(oob_result)
    sr = stable_runs(oob_result, hashes, T=T, L=L)
    sr["hashes"] = hashes
    n = len(sr["frames"]); n_in = sum(r["length"] for r in sr["runs"])
    print(f"Stability (dHash, T={T} bits, L={L} frames): {len(sr['runs'])} runs, "
          f"{n_in} of {n} kept frames in runs ({100 * n_in / n:.0f}%)")
    return sr


# ---------------------------------------------------------------------------
# Inspection: prints, plots, filmstrips (for notebooks)
# ---------------------------------------------------------------------------

def read_frames_at(video_path, indices):
    """Read specific frames by sequential decoding (exact original frame numbers).
    Returns {frame number: full BGR frame}."""
    wanted = set(int(i) for i in indices)
    out, i = {}, 0
    cap = cv2.VideoCapture(video_path)
    while wanted - out.keys():
        ret, frame = cap.read()
        if not ret:
            break
        if i in wanted:
            out[i] = frame
        i += 1
    cap.release()
    return out


def print_runs(sr, show_dropped=True, show_dists=False):
    """Counts of kept frames in / not in runs, then every stretch in video order, grouped by
    kept segment: kept runs (>= L frames) and dropped ones (< L), with how far their frames are
    from the anchor and what ended them."""
    n = len(sr["frames"])
    n_in = sum(r["length"] for r in sr["runs"])
    n_out = sum(d["length"] for d in sr["dropped"])
    T, L = sr["params"]["T"], sr["params"]["L"]
    print(f"T={T} bits, L={L} frames | {n} kept frames: {n_in} in {len(sr['runs'])} runs ({100*n_in/n:.0f}%), "
          f"{n_out} not in runs ({100*n_out/n:.0f}%, in {len(sr['dropped'])} stretches shorter than L)")

    items = [("run", r) for r in sr["runs"]] + ([("dropped", d) for d in sr["dropped"]] if show_dropped else [])
    seg = None
    for kind, x in sorted(items, key=lambda t: t[1]["first_frame"]):
        if x["segment"] != seg:
            seg = x["segment"]
            print(f"\n  kept segment {seg[0]}-{seg[1]}:")
        label = f"run {x['run_id']:>2}" if kind == "run" else "dropped"
        ended = (f"ended by frame {x['end_frame']} at {x['end_dist']} bits" if x["end_frame"] is not None
                 else "ended with the kept segment")
        print(f"    {label:>7}  frames {x['first_frame']:>4}-{x['last_frame']:<4} {x['length']:>3} frames "
              f"({x['duration_s']:4.2f} s)  anchor {x['anchor']:>4} | furthest from anchor: {max(x['dists'])} bits | {ended}")
        if show_dists:
            print(f"             distances to anchor: {x['dists']}")


def break_distances(sr):
    """Every break (a frame more than T from its anchor, which ended a stretch), counted by
    its distance to the old anchor."""
    T = sr["params"]["T"]
    d = np.array([x["end_dist"] for x in sr["runs"] + sr["dropped"] if x["end_dist"] is not None])
    if d.size == 0:
        print(f"no breaks at T={T}")
        return
    print(f"{len(d)} breaks at T={T}: median distance {np.median(d):.0f}, "
          f"{np.mean(d <= T + 2):.0%} within {T + 2} bits (just over T), {np.mean(d > 2 * T):.0%} above {2 * T} bits")
    vals, counts = np.unique(d, return_counts=True)
    print("  bits at the break: " + ", ".join(f"{v}: {c}" for v, c in zip(vals, counts)))


def plot_distances(sr, title=""):
    """x = original frame number. Top: distance of each frame to its anchor, T dashed,
    kept runs shaded green, new anchors marked. Bottom: distance to the previous analysed frame."""
    T = sr["params"]["T"]
    fr = sorted(sr["frames"])
    to_anchor = [sr["frames"][f]["dist_to_anchor"] for f in fr]
    cons = [(f, sr["frames"][f]["dist_to_prev"]) for f in fr if sr["frames"][f]["prev"] is not None]
    anchors = [x["anchor"] for x in sr["runs"] + sr["dropped"]]

    fig, ax = plt.subplots(2, 1, figsize=(16, 7), sharex=True)
    for a in ax:
        for r in sr["runs"]:
            a.axvspan(r["first_frame"], r["last_frame"], color="green", alpha=0.15)
    ax[0].plot(fr, to_anchor, ".-", lw=0.8, ms=3)
    ax[0].plot(anchors, [0] * len(anchors), "|", color="red", ms=12, label="new anchor")
    ax[0].axhline(T, color="red", ls="--", lw=1, label=f"T = {T}")
    ax[0].set_ylabel("distance to anchor (bits)"); ax[0].legend(loc="upper right")
    ax[1].plot([c[0] for c in cons], [c[1] for c in cons], ".", ms=4, color="tab:orange")
    ax[1].axhline(T, color="red", ls="--", lw=1)
    ax[1].set_ylabel("distance to previous frame (bits)"); ax[1].set_xlabel("original frame number")
    ax[0].set_title(f"{title}  T={T}, L={sr['params']['L']}: green = kept runs")
    plt.tight_layout(); plt.show()


def filmstrip(sr, first_frame, n=16, cols=8):
    """Consecutive kept frames from `first_frame` on (an original frame number; the strip starts
    at the first kept frame at or after it). Each tile: frame number, the previous analysed frame
    and the anchor it is compared with, and the distance to each. A new anchor (red title) shows
    the break: its distance to the old anchor. Border: green = in a kept run, grey = dropped."""
    T = sr["params"]["T"]
    fr = sorted(f for f in sr["frames"] if f >= first_frame)[:n]
    if not fr:
        print(f"no kept frames at or after frame {first_frame}")
        return
    imgs = read_frames_at(sr["video_path"], fr)
    stretches = sr["runs"] + sr["dropped"]
    broke = {x["end_frame"]: (x["anchor"], x["end_dist"]) for x in stretches if x["end_frame"] is not None}
    rows = int(np.ceil(len(fr) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(2.6 * cols, 3.8 * rows))
    ax = np.atleast_1d(ax).ravel()
    for a, f in zip(ax, fr):
        info = sr["frames"][f]
        rect = cv2.resize(inner_rectangle(imgs[f]), (231, 270), interpolation=cv2.INTER_AREA)
        a.imshow(cv2.cvtColor(rect, cv2.COLOR_BGR2RGB))
        in_run = info["run_id"] is not None
        for sp in a.spines.values():
            sp.set_edgecolor("green" if in_run else "grey"); sp.set_linewidth(4)
        a.set_xticks([]); a.set_yticks([])
        run = f"run {info['run_id']}" if in_run else "dropped"
        prev = (f"prev fr {info['prev']}: {info['dist_to_prev']} bits" if info["prev"] is not None
                else "prev: - (segment start)")
        if info["anchor"] == f:                                     # this frame starts a stretch
            if f in broke:
                old_anchor, d = broke[f]
                anch = f"NEW ANCHOR: {d} bits from\nold anchor fr {old_anchor} (> T={T})"
            else:
                anch = "NEW ANCHOR: start of\nkept segment"
        else:
            anch = f"anchor fr {info['anchor']}: {info['dist_to_anchor']} bits\n"
        a.set_title(f"fr {f} ({run})\n{prev}\n{anch}", fontsize=8,
                    color="red" if info["anchor"] == f else "black")
    for a in ax[len(fr):]:
        a.axis("off")
    plt.tight_layout(h_pad=2.0); plt.show()


def filmstrip_runs(sr, context=1, max_n=48, cols=8):
    """Filmstrip of every kept run, one after another, with `context` analysed frames before
    and after each run so the breaks at both ends are visible. Long runs cut at max_n tiles."""
    all_fr = sorted(sr["frames"])
    pos = {f: i for i, f in enumerate(all_fr)}
    for r in sr["runs"]:
        i0 = max(0, pos[r["first_frame"]] - context)
        i1 = min(len(all_fr) - 1, pos[r["last_frame"]] + context)
        n = i1 - i0 + 1
        ended = (f"ended by frame {r['end_frame']} at {r['end_dist']} bits" if r["end_frame"] is not None
                 else "ended with the kept segment")
        print(f"\nrun {r['run_id']}: frames {r['first_frame']}-{r['last_frame']}, {r['length']} frames "
              f"({r['duration_s']} s), anchor {r['anchor']}, {ended}"
              + (f"  [showing first {max_n} of {n} tiles]" if n > max_n else ""))
        filmstrip(sr, all_fr[i0], n=min(n, max_n), cols=cols)


def summarize_runs(*srs, blur=None, min_pass=0.7):
    """One summary line per run result (e.g. the same video with different T / L). With `blur`
    (main(...)["blur"]), also how many runs have at least `min_pass` of their frames passing
    the blur gate."""
    passing = set(blur["frames"]) if blur is not None else None
    for sr in srs:
        n = len(sr["frames"]); n_in = sum(r["length"] for r in sr["runs"])
        line = (f"T={sr['params']['T']:>2} bits, L={sr['params']['L']:>2}: "
                f"{len(sr['runs']):>2} runs, {n_in:>4}/{n} frames in runs ({100*n_in/n:3.0f}%), "
                f"median run {np.median([r['length'] for r in sr['runs']]) if sr['runs'] else 0:4.0f} frames")
        if passing is not None:
            ok = [r for r in sr["runs"] if np.mean([f in passing for f in r["frames"]]) >= min_pass]
            line += f" | runs passing blur gate (>= {min_pass:.0%}): {len(ok)}"
        print(line)
