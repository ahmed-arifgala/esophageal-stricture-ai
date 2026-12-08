"""
AI Stricture pipeline: runs every stage on one video, in order.

    1. out-of-body detection   preprocessing.py   (Decisions 3-11, 14)
    2. blur gate               preprocessing.py   (Decisions 12-13)
    3. stable runs (dHash)     stability.py       (Decisions 15-17)

Imports only go one way (main -> stability -> preprocessing, main -> preprocessing),
so there is no circular import. New stages get their own file and one step here.

Use in a notebook:
    from main import main
    r = main(video_path)

Or from a terminal, for one or more videos:
    python main.py "path/to/video1.mp4" "path/to/video2.mp4"
"""

import sys

from preprocessing import run_out_of_body_detector_pipeline, octagon_mask, blur_gate
from stability import run_stability


def main(video_path, plot=False):
    """
    Run every stage of the pipeline on one video:

        1. run_out_of_body_detector_pipeline   out-of-body detection (Decisions 3-11, 14)
        2. octagon_mask                        mask for the black octagon corners (Decision 12)
        3. blur_gate                           drop the blurriest 20% of kept frames (Decision 13)
        4. run_stability                       stable runs (dHash) on the kept frames (Decisions 15-17)

    plot=True shows the out-of-body detector's plots.

    Returns a dict -- each stage's result complete and separate, linked by the original
    frame numbers (Decision 14):
        video_path
        out_of_body   result of run_out_of_body_detector_pipeline (kept segments, ...)
        blur          result of blur_gate (frames passing, scores, threshold, ...)
        runs          result of run_stability (stable runs on the kept frames)
    or None if the video could not be read.
    """
    # 1. out-of-body detection
    oob = run_out_of_body_detector_pipeline(video_path, plot=plot)
    if oob is None:
        print(f"Could not read video: {video_path}")
        return None

    # 2. creates a mask for black region on all four corners of frame
    mask = octagon_mask()

    # 3. blur gate on the kept frames
    blur = blur_gate(oob, mask)
    print(f"\nBlur gate: {blur['n_in']} scored, {blur['n_out']} pass "
          f"(dropped {blur['n_in'] - blur['n_out']} below score {blur['threshold']:.1f})")

    # 4. stable runs (dHash) on the kept frames
    runs = run_stability(oob)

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
