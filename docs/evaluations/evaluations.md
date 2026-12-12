# Evaluations 

The following evaluation reports compare the metrics obtained with the `baseline` preset, `ORB2` local features + `DBOW3`, against the presets `ROOT_SIFT` + `DBOW3_INDEPENDENT`, and `SUPERPOINT` + `DBOW3_INDEPENDENT`. The results have been obtained by running `./main_evaluation_slam.py` with the json configuration files contained in the subfolders `EVAL_TUM`, `EUROC` and `KITTI`, respectively. 

The data have been obtained by running the script [main_evaluation_slam.py](../../main_evaluation_slam.py) and using the json configuration files in the folder [pyslam/evaluation/slam/configs/](../../pyslam/evaluation/slam/configs/).

**Reports**:
- [TUM](./EVAL_TUM/report.pdf)
- [EUROC](./EVAL_EUROC/report.pdf)
- [KITTI](./EVAL_KITTI/report.pdf)


<p align="center">
<img src="../../images/evaluations.png" alt="pySLAM Evaluations"  /> 
</p>