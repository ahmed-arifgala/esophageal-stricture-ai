"""
AI Stricture pipeline: runs every stage on one video, in order.

    1. out-of-body detection   preprocessing.py   (Decisions 3-11, 14)
    2. blur gate               preprocessing.py   (Decisions 12-13, 18)
    3. stable runs (dHash)     stability.py       (Decisions 15-17, 19, 20)
    4. non-blurry runs         non_blur_runs.py   (Decisions 21-22)

Imports only go one way (main -> non_blur_runs -> stability -> preprocessing,
main -> preprocessing), so there is no circular import. New stages get their own
file and one step here.

Use in a notebook:
    from main import main
    r = main(video_path)

Or from a terminal, for one or more videos:
    python main.py "path/to/video1.mp4" "path/to/video2.mp4"
"""

import sys

from preprocessing import run_out_of_body_detector_pipeline, octagon_mask, blur_gate
from stability import run_stability
from non_blur_runs import get_non_blur_runs


def main(video_path, plot=False):
    """
    Run every stage of the pipeline on one video:

        1. run_out_of_body_detector_pipeline   out-of-body detection (Decisions 3-11, 14)
        2. octagon_mask + blur_gate            blur score of every kept frame, drop the
                                               blurriest 20% (Decisions 12-13, 18)
        3. run_stability                       stable runs (dHash) on all kept frames
                                               (Decisions 15-17, 19, 20)
        4. get_non_blur_runs                   blur rule for runs + blur fallback +
                                               stability ladder (Decisions 21-22)

    plot=True shows the out-of-body detector's plots.

    Returns a dict -- each stage's result complete and separate, linked by the original
    frame numbers (Decision 14):
        video_path
        out_of_body   result of run_out_of_body_detector_pipeline (kept segments, ...)
        blur          result of blur_gate (frames passing, scores, threshold, ...)
        runs          result of get_non_blur_runs (usable runs with only their sharp
                      frames, status, and the stable runs they refer to)
    or None if the video could not be read.
    """
    # 1. out-of-body detection
    oob = run_out_of_body_detector_pipeline(video_path, plot=plot)
    if oob is None:
        print(f"Could not read video: {video_path}")
        return None

    # 2. blur gate on all kept frames, inside the octagon mask
    mask = octagon_mask()
    blur = blur_gate(oob, mask)
    print(f"\nBlur gate: {blur['n_in']} scored, {blur['n_out']} pass "
          f"(dropped {blur['n_in'] - blur['n_out']} below score {blur['threshold']:.1f})")

    # 3. stable runs (dHash) on all kept frames
    sr = run_stability(oob)

    # 4. blur rule for the runs + fallbacks -> usable, non-blurry runs
    runs = get_non_blur_runs(oob, sr, blur)

    return {
        "video_path": video_path,
        "out_of_body": oob,
        "blur": blur,
        "runs": runs,
    }

if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(f"\n===== {path}")
        main(path)
