# Structure from motion and NeRF

WPI RBE/CS 549 team coursework by Mobeen Hameed and Lev Giffune. Phase 1 reconstructs a sparse scene and camera poses from five calibrated images with supplied feature correspondences. Phase 2 contains the separate NeRF experiments.

[Reconstruction walkthrough](docs/portfolio/sfm-reconstruction.mp4) · [Reconstruction poster](docs/portfolio/sfm-reconstruction.webp) · [Example run metrics](docs/portfolio/metrics.json)

## Run the five-view reconstruction

With Python 3.11, from the repository root:

```sh
python -m pip install -r Phase1/requirements.txt
python Phase1/Wrapper.py --output-dir results/sfm --seed 7
python Phase1/TestDataSmoke.py
python Phase1/TestPnPPipeline.py
```

The pipeline estimates the two-view geometry, triangulates points, registers additional views with PnP RANSAC, and refines the poses and points with sparse bundle adjustment. The example writes reprojection overlays, `reconstruction.npz` (points and camera centers), and `metrics.json`.

The reported RMSE is the square root of the mean squared 2D reprojection distance in pixels. Each bundle-adjustment row compares the same accepted observations before and after refinement. The in-pipeline gate rejects high-error correspondences. These are fit errors on the input observations. Scale is arbitrary and the demonstration uses a sparse point cloud.

The smoke tests cover two-view geometry on the supplied data and camera registration on synthetic points with injected outliers. See `Phase2/` for the separate NeRF implementation.
