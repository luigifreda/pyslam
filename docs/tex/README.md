# pySLAM document

`document.tex` is the paper-style description of pySLAM: its architecture, the methods it integrates, and its experimental evaluation. It is a work in progress: some evaluations are partial, and each says so in its own section. `document.pdf` is the compiled version.

## Build

From this folder (`images` is a link to the repository's `images` folder, so build here, not in a copy):

```bash
latexmk -pdf document.tex     # pdflatex + bibtex, as many passes as needed
latexmk -c                    # remove the auxiliary files
```

## Sources of the results

- SLAM tables (TUM RGB-D, EuRoC, KITTI): [docs/evaluations](../evaluations/evaluations.md), produced by `main_evaluation_slam.py`.
- Scene from Views on a consumer GPU: produced by `main_evaluation_scene_from_views.py` with `pyslam/evaluation/scene_from_views/configs/evaluation_tum_consumer_gpu.json`. The figure is `images_tex/sfv_gpu_memory.pdf` (`plots/gpu_memory.pdf` of the run).
