"""Runs the five pipeline phases in order, or a single phase with --phase N.

Usage
-----
    python run_pipeline.py           # run all phases
    python run_pipeline.py --phase 1 # run only Phase 1
"""

import argparse

from config import MAPS_DIR, OUTPUT_DIR, SENSITIVITY_DIR


def main():
    parser = argparse.ArgumentParser(
        description="Skyline-to-Sea trail optimisation pipeline"
    )
    parser.add_argument(
        "--phase",
        type=int,
        choices=[1, 2, 3, 4, 5],
        help="Run only this phase (default: run all phases in sequence)",
    )
    args = parser.parse_args()
    # Phase 1 normally creates these; a run that starts later needs them too.
    for d in (OUTPUT_DIR, MAPS_DIR, SENSITIVITY_DIR):
        d.mkdir(parents=True, exist_ok=True)

    if args.phase is None or args.phase == 1:
        from phase1_preprocess import run_phase1

        layers = run_phase1()
    else:
        layers = None  # downstream phases load from disk if Phase 1 is skipped

    if args.phase is None or args.phase == 2:
        from phase2_calculus import run_phase2

        layers = run_phase2(layers)

    if args.phase is None or args.phase == 3:
        from phase3_exclusion_penalty import run_phase3

        layers = run_phase3(layers)

    if args.phase is None or args.phase == 4:
        from phase4_pathfinding import run_phase4

        layers = run_phase4(layers)

    if args.phase is None or args.phase == 5:
        from phase5_analysis_viz import run_phase5

        layers = run_phase5(layers)

    if args.phase is None:
        print("\nAll completed phases finished.")


if __name__ == "__main__":
    main()
