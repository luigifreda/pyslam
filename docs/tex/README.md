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

## Equations and example figures

The architecture sections define pose conventions, geometric tracking/BA, the hybrid and semi-direct photometric warps, the seed uncertainty model, and the direct backend's measurement terms. The evaluation section defines alignment, ATE, relative-pose errors, the discrete AUC convention, and point-cloud metrics. These definitions describe the implemented paths; the direct pipeline's local BA is geometric.

The notation uses bold lower-case vectors, bold upper-case matrices, ordinary lower-case scalars, upper-case function symbols, world-to-camera poses, and left-multiplicative Lie increments. Camera centres are derived from the inverse pose. The paper's notation does not change API or file conventions: captured camera-to-world arrays still contain the inverse of the paper's pose matrix. Reprojection, relative-pose metrics, direct warps, and BA use the same convention throughout the equations.

The dedicated **Exponential Maps and Manifold Optimization** subsection adapts Appendix I.C--F of the author's PLVS manuscript, omitting line-specific models. It develops Rodrigues' formula, the coupled SE(3) translation, generators and derivatives at zero local increment, projection/geometric/photometric Jacobians, and the iterative solve/update procedure. It uses this paper's translation-first coordinates, explains the SO(3) left Jacobian and its small-angle limits, and distinguishes g2o/GTSAM solver conventions. The solver subsection gives the explicit right-camera-to-world versus left-world-to-camera update conversion (block permutation and sign), the GTSAM exponential-map build option and alternative chart, and consistent residual/Jacobian sign choices.

The indirect-SLAM math includes monocular/stereo measurement models, octave-weighted residuals, the pose and landmark Jacobians, damped pose refinement, joint BA and Schur elimination, and the g2o similarity-graph residual. Lie-algebra use is explained separately for pose refinement, image-space patch updates, BA, and monocular/metric loop correction; the optional GTSAM path retains its native pose storage and retraction. The inverse-depth section cites Vogiatzis--Hernández and SVO for the filter, and Bishop's *Pattern Recognition and Machine Learning* for distributional and approximate-inference background. Barfoot's *State Estimation for Robotics* supports the manifold-optimization discussion.

Camera Models precedes Exponential Maps, so projection and back-projection are introduced before the optimization derivatives.

Map notation is reused across the architecture and objectives: `M_s=(K,P)` denotes the sparse keyframe/landmark map, and `M_v` the optional volumetric state. The paper traces creation and maintenance through initialization, tracking, Local Mapping, queued fusion, and loop-correction rebuilds, with an explicit world-cloud back-projection equation. Direct and descriptor maps carry distinct superscripts; the direct launcher currently has no volumetric integration hookup. Dense reconstructed/evaluated clouds use `C` rather than the sparse-landmark symbol `P`. Reference-frame `r` is distinct from upright stereo-camera `R`; depth images, point-depth functions, and nearest-cloud distances have separate symbols.

Paper geometry rendering now uses `scripts/pangolin_paper_renderer.py`, which initializes the production `Viewer3D` Pangolin context and uses its native `glutils` point, trajectory, and camera drawers. It runs in an EGL headless context, hides the UI, fits a deterministic oblique view, and reads the actual OpenGL framebuffer. Matplotlib only arranges the captured image and labels. Metadata records the graphics renderer, bounds, viewpoint, pixel size, and exact displayed counts. The sparse stage also extracts eight candidate frames and a contact sheet from `images/pyslam.gif`, with explicit historical-demo provenance; those images are not experiment results. All these operations remain inside the idle-gated stage.

The three example figures (sparse map, dense mapping, Scene from Views) are repository screenshots, and their captions say so: Figure 3 is `images/kitti-stereo.png`, the other two are `images/dense-reconstruction2.png` and `images/scene_from_views.png`. The renderings regenerated on 2026-12-20 were not used: the TUM `fr1_desk` sparse map, dense fusion and SOLV3R views were harder to read than the screenshots. They are kept in `results/paper_figures_2026_12_20/` (`sparse_rendered/`, `rendered/`), and the worker below can still publish them on request.

## Regenerate only when CPU and GPU are very quiet

`scripts/idle_resources.py` requires all of the following: one-minute CPU load at most 2.0, five-minute load at most 4.0, sampled CPU utilization at most 15%, CPU pressure (avg10) at most 5%, at least 9 GiB free VRAM, and no existing GPU compute process. GPU utilization is recorded but not checked, because it includes the desktop: an interactive session keeps it at 20–40% with no compute process. Missing GPU telemetry fails the check. The worker requires three consecutive qualifying checks a minute apart before each stage, so a brief lull is insufficient. While running, it stops its own child job if another GPU compute process appears or substantial CPU contention persists, then waits for idle conditions again.

The local worker is `scripts/regenerate_when_idle.py`. Without options it publishes nothing; `--figure3` selects the Figure 3 rendering and `--dense-and-sfv` the other two. It waits using the Python standard library and reuses valid completed captures. It first stages a replacement for Figure 3: an actual RGB input beside all 6,201 saved landmarks, the final camera path, and sampled keyframe frustums in the native SLAM world frame. This rendering needs no new SLAM, dense fusion, or model inference. After publishing Figure 3 and rebuilding the PDF, it stops: the dense-mapping and Scene from Views figures keep the repository screenshots. With `--dense-and-sfv` it also captures and renders those two reconstructions and publishes their validated bundle, which does not touch Figure 3. Fresh renderings from 2026-12-20 are kept in `results/paper_figures_2026_12_20/rendered/` but were not used: as point splats from an oblique view, they were harder to read than the screenshots. It backs up the source/PDF/assets and rolls back a publication if its build or opening-page check fails. The title, abstract, notation, and first-page teaser are preserved. Changes to the generator, the worker, the idle monitor, `scripts/pangolin_paper_renderer.py`, or `pyslam/viz/viewer3D.py` while the job is queued make it stop for review. Every new run publishes Figure 3 again.

A low-priority local service can run the worker while the laptop is awake (no cloud execution):

```bash
systemd-run --user --unit=pyslam-paper-figures-idle --collect \
  -p Nice=19 -p CPUQuota=150% -p MemoryMax=16G -p MemorySwapMax=0 \
  --working-directory=/path/to/pyslam \
  /path/to/pyslam-venv/bin/python -u docs/tex/scripts/regenerate_when_idle.py \
  --base-path /path/to/rgbd_datasets/tum
```

Inspect or stop it with:

```bash
systemctl --user status pyslam-paper-figures-idle
journalctl --user -u pyslam-paper-figures-idle -n 20
systemctl --user stop pyslam-paper-figures-idle
```

Status, logs, raw captures, staging assets, and backups are under `results/paper_figures_2026_12_20/` (gitignored). `COMPLETED.md` is written only after successful publication. The included checks can be run without NumPy, CUDA, or inference:

```bash
python docs/tex/scripts/test_idle_regeneration.py
```

## Capture and rendering settings

The existing ORB2 RGB-D capture has 301 input frames, 300 tracked frames, 6,201 map points, and 68 keyframes. Its poses/points and configuration are in `slam.npz` and `slam.json`. The earlier empty legacy TSDF capture is invalid and must not be reused. The cause is Open3D 0.20.0, whose legacy `ScalableTSDFVolume` allocates no voxels, even for a synthetic plane (0.19 works). The same class was used by pySLAM's TSDF integrator, so both now use `pyslam/dense/tsdf_volume.py`, based on the tensor `VoxelBlockGrid` and tested in `tests/dense/test_tsdf_volume.py`. The figure displays the mesh vertices, and the metadata records the Open3D version and extraction method. The worker rejects the empty capture, and the generator validates depth units, valid depth pixels, and a nonempty output before saving a successful result. The interrupted CPU SOLV3R attempt produced no result. Future SOLV3R capture uses CUDA and refuses a silent CPU fallback.

The stages use ORB2 with the Python orchestrator and C++ core, synchronous local mapping, no loop closure, and frames 0--300; measured RGB-D fusion at estimated poses from every fifth frame in 30--300; and SOLV3R on 16 evenly spaced RGB views in 30--300, using the released cached weights, 16 solver calls, long side 504, and CUDA bf16 autocast with fp32 weights. No intrinsics or depth are supplied to the model. The script runs offline and needs those weights cached beforehand.

Rendering of the dense and Scene from Views figures uses saved outputs with SE(3) display alignment for SLAM, Sim(3) for SOLV3R, common axes/viewpoint/reference bounds, a 10 cm crop margin, and at most 120,000 displayed points. Reference RGB and measured geometry are shown explicitly. Ground truth is not used to estimate SLAM/model poses or fuse the SLAM reconstruction. No ICP is applied. These illustrations are separate from the benchmark tables.

Staged `example_figures.json` and `fresh_run_summary.json` record configurations, model checkpoint identity, source and raw-data hashes, and crop/sample counts. They are published with the images only after success. All required assets are included locally, so building the PDF does not require the raw captures or inference.

To refresh only the two archived GPU trajectory plots, from the repository root:

```bash
python docs/tex/scripts/export_example_figures.py
```

This copies existing plots byte for byte, performs no rendering or inference, and preserves the reconstruction assets. It requires `results/eval_scene_from_views_2026_12_19_consumer_gpu/`.
