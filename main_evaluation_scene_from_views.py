#!/usr/bin/env -S python3 -O
"""
* This file is part of PYSLAM
*
* Copyright (C) 2016-present Luigi Freda <luigi dot freda at gmail dot com>
*
* PYSLAM is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* PYSLAM is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with PYSLAM. If not, see <http://www.gnu.org/licenses/>.

Evaluate the scene_from_views methods on datasets with ground truth: camera poses (ATE after Sim(3)
alignment, pairwise relative-pose errors, AUC@30) and 3D reconstruction (accuracy, completeness,
Chamfer distance, F-score against the cloud of the ground-truth depth).

Usage:
    # run the evaluation of a config (results in results/eval_scene_from_views_<date>/)
    $ ./main_evaluation_scene_from_views.py -c pyslam/evaluation/scene_from_views/configs/evaluation_tum.json
    # only some methods (names or labels of the config)
    $ ./main_evaluation_scene_from_views.py --methods VGGT SOLV3R
    # resume or extend an evaluation in an existing output folder (jobs already done are skipped)
    $ ./main_evaluation_scene_from_views.py -o results/eval_scene_from_views_<date>/tum
    # only rebuild the report of an existing output folder
    $ ./main_evaluation_scene_from_views.py --just-create-report -o results/eval_scene_from_views_<date>/tum
    # list the jobs without running them
    $ ./main_evaluation_scene_from_views.py --dry-run
"""

import argparse
import os

from pyslam.evaluation.scene_from_views.scene_from_views_evaluation_manager import (
    SceneFromViewsEvaluationManager,
)

kRootFolder = os.path.dirname(os.path.realpath(__file__))
kEvaluationFolder = os.path.join(kRootFolder, "pyslam/evaluation/scene_from_views")
default_config_file_path = os.path.join(kEvaluationFolder, "configs", "evaluation_tum.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate the scene_from_views methods on datasets with ground truth.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-c",
        "--config-file",
        type=str,
        default=default_config_file_path,
        help="Path of the evaluation configuration file",
    )
    parser.add_argument(
        "-o",
        "--output-path",
        type=str,
        default=None,
        help="Output folder (default: results/eval_scene_from_views_<date>/<output_path of the config>)",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Run only these methods (names or labels of the config)",
    )
    parser.add_argument(
        "--just-create-report",
        action="store_true",
        help="Only create the report of the output folder given with -o",
    )
    parser.add_argument("--dry-run", action="store_true", help="List the jobs without running them")
    args = parser.parse_args()

    if args.just_create_report:
        assert args.output_path, "Please give the output folder with -o"
        config_file = os.path.join(args.output_path, os.path.basename(args.config_file))
        if not os.path.exists(config_file):
            config_file = args.config_file
        manager = SceneFromViewsEvaluationManager(
            config_file, output_path=args.output_path, just_create_report=True
        )
    else:
        manager = SceneFromViewsEvaluationManager(
            args.config_file, output_path=args.output_path, just_create_report=args.dry_run
        )
        if args.dry_run:
            for job in manager.create_jobs(args.methods):
                print(
                    f"{job['dataset']} / {job['frame_set']} / {job['method_label']}: frames {job['frame_ids']}"
                )
            raise SystemExit(0)
        manager.run_evaluation(args.methods)

    table = manager.create_report()
    if table is not None:
        print(table.to_markdown(index=False, floatfmt=".4f"))
    print("Done.")
