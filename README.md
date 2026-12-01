# Parallaxine

Parallaxine is a geometric computer vision engine in dependency-free C++20 that renders its own test images, so every result can be compared with an exact truth, together with a web page of six interactive stereograph cards.

[Open the live demo](https://videogameoutlaw.github.io/parallaxine/)

![A stereo pair rendered by the engine, with the disparity, optical flow and superpixels it computed from them](docs/hero.png)

> Built by Claude Opus 5.5, published as an experiment.

Nothing here reads a photograph. A small ray caster draws textured scenes through pinhole, radial-tangential or fisheye lenses, with noise and motion blur. The rest of the engine has to recover what the ray caster already knows: depths, poses, lens parameters, motion, labels.

## What is in it

- **Images:** PNG and PNM codecs with an own inflate and deflate; separable and recursive Gaussians, pyramids, antialiased warps, integral images, morphology, exact distance transform, components, Canny, Hough, MSER.
- **Features:** Harris and FAST corners with subpixel refinement, a DoG detector with gradient-histogram descriptors, rotated binary descriptors, KD forest and LSH matching, ratio and mutual tests.
- **Solvers:** homography; 7-point, 8-point and 5-point relative pose; P3P with all roots; PnP over all local minima; similarity alignment; optimal triangulation; plane-and-parallax completion for degenerate scenes.
- **Robust estimation:** RANSAC with MSAC scoring, PROSAC ordering, local optimisation and the stopping rule for sampling without replacement.
- **Calibration:** Zhang's method for three lens models with covariance, a checkerboard detector, error-correcting fiducial markers, hand-eye calibration.
- **Reconstruction:** bundle adjustment with a sparse Schur complement, robust losses and covariance; rotation averaging; pose graphs with loop edges; incremental structure from motion; rectification, semi-global stereo, PatchMatch multi-view stereo, TSDF fusion, marching cubes, point-to-plane ICP.
- **Motion:** pyramidal inverse compositional Lucas-Kanade (translation and affine), TV-L1 flow, direct RGB-D odometry, background mixture models, multi-object tracking with Kalman filters and the Hungarian method.
- **Energies:** max-flow, alpha expansion, stroke segmentation, mean shift, SLIC, snakes, Poisson blending, seam carving, panoramas with bundle-adjusted rotations and multiband blending.
- **Web page:** epipolar lines for a camera you drag, RANSAC draw by draw, bundle adjustment step by step, a slice through the stereo cost volume, graph-cut masks from strokes, and marker decoding with bits you flip. Canvas 2D and strict TypeScript, no framework.

## How it works

**Minimal solvers.** The five-point solver writes the essential matrix as a combination of four null vectors, builds the ten cubic constraints, and reduces them to the determinant of a 3 × 3 polynomial matrix in one unknown. The degree-ten polynomial is solved twice, by a Sturm chain and by recursion on its derivative. Where the two disagree, the null-space basis is rotated and solved again, because a root far from the origin of one basis is ordinary in another.

**Bundle adjustment.** Each point touches only the cameras that see it, so its 3 × 3 block is inverted alone and the points drop out. What remains couples cameras that share points. It is stored as a row envelope and factored in place. Poses are updated on SO(3) with analytic Jacobians, which the tests compare with dual numbers.

**Dense stereo.** Matching costs are Hamming distances between census strings. Semi-global matching adds the cheapest path cost from eight directions. A V-shaped fit gives the subpixel part, and the right image checks the left.

**Graph cuts.** Two-label problems are solved exactly as a max-flow by Dinic's method with an explicit stack. More labels go through alpha expansion, where each move is one such cut.

[docs/METHODS.md](docs/METHODS.md) covers every part and what it is checked against.

## Run it

```sh
cmake -S . -B build && cmake --build build -j 4     # or ./build.sh, which only needs a compiler

build/parallaxine render --set sfm --out views                 # eight views and truth.json
build/parallaxine sfm views/view*.png --f 288 --ply cloud.ply --json poses.json
build/parallaxine match views/view02.png views/view03.png --svg matches.svg

build/parallaxine render --set stereo --out pair
build/parallaxine stereo pair/view00.png pair/view01.png --baseline 0.35 --out disparity.png --ply depth.ply

build/parallaxine render --set boards --lens radtan --k=-0.2,0.06 --out boards
build/parallaxine calibrate boards/*.png --cell 0.0545454545 --lens radtan

build/parallaxine render --set pano --out turn && build/parallaxine stitch turn/*.png --out panorama.png
build/parallaxine render --set flow --out move && build/parallaxine flow move/view00.png move/view01.png --out flow.png --svg arrows.svg
build/parallaxine marker draw --id 7 --out m.png && build/parallaxine marker detect m.png
build/parallaxine help
```

Rendered sets use a focal length of 0.9 times the image width unless `--f` says otherwise, and every command assumes the same default.

## Test it

```sh
build/parallaxine_tests                        # all tests, or pass a part of a name
python3 tools/oracle.py build/parallaxine      # independent checks, Python standard library only
build/parallaxine_fuzz 20000 1                 # parser and solver fuzzing
python3 tools/mutants.py build                 # 35 planted bugs; needs the objects of ./build.sh
cd web && npm ci && npm run build && npm test  # TypeScript engine against build/parallaxine, and every card
npm run e2e                                    # needs a Playwright Chromium
```

## Measured results

From the test run on the development machine (Apple clang 17, Intel). The tests print these lines and fail when they get worse.

| Test | Result |
| --- | --- |
| Five-point solver, 5000 random configurations, a fifth of them planar | truth among the roots in 4999, median error 7e-15 |
| Five-point solver against numeric search, 120 configurations | 548 roots found numerically, none missing |
| Seven-point solver, 2000 configurations | truth in 2000; a dense search found no root the solver lacked |
| P3P, 5000 configurations | truth in 5000; a dense search over 400 found 831 roots, none missing |
| PnP, 3000 configurations (planar, off-centre, noisy) | no failures; never worse than the minimum reached from the truth |
| RANSAC with 40% outliers, 60 trials each | H, F, E, PnP and similarity correct in all 60 |
| Stopping rule at 95% | clean sample seen in 94.8%, 95.3% and 96.3% of 1500 repetitions at 30, 50 and 70% inliers |
| Calibration chi-square, 60 trials per lens | 3.8 for 4 parameters, 10.0 for 9, 8.5 for 8 |
| Bundle adjustment covariance, 150 trials | chi-square 17.2 for 17 degrees of freedom |
| Checkerboard corners on rendered views | 12 of 12 boards per lens, rms 0.05 px |
| Marker detection on rendered views | 40 of 40, corner rms 0.23 px, no false alarm on four textured scenes |
| Structure from motion, 8 rendered views | 8 registered, 1341 points, rms 0.27 px, largest centre error 0.0014 on a 3.4 baseline |
| Semi-global stereo against true disparity, 320 × 240 | clean: mean error 0.19 px, 1.1% over one pixel (census alone 10.2%); noise 0.02: 0.36 px, 4.4% (census alone 38.8%) |
| Rectified pair of turned, distorted cameras | median relative depth error 0.7% |
| PatchMatch, five 160 × 120 views | median relative depth error 0.32%, 85% of all pixels within 2% |
| TSDF and marching cubes on a fused sphere | rms 0.12 of a voxel; closed surface, Euler characteristic 2 |
| TV-L1 flow, 160 × 120, true motion 2.7 to 4.6 px | endpoint error 0.06 to 0.10 px, at most 0.4% over one pixel |
| Direct odometry, five pairs | largest errors 0.00005 rad and 0.0003 for motions near 0.02 rad and 0.05 |
| Planted bugs | 35 of 35 caught |

Timings on the same machine (Xeon E5-1680 v2, 2013) while other jobs kept its load average near 11, median of five. Treat them as upper bounds; repeated runs differed by up to a factor of two.

```
threads: 4
render 320x240, 9 rays per pixel                 124.99 ms
PNG encode 320x240 RGB                            41.54 ms
  103610 bytes from 230400
PNG decode                                         6.92 ms
Gaussian sigma 4, separable                        1.19 ms
Gaussian sigma 4, recursive                        0.77 ms
DoG detect and describe                          130.14 ms
  1742 and 1802 keypoints
KD forest matching, mutual                        94.33 ms
  1357 matches
five-point solver                                  0.11 ms
seven-point solver                                 8.57 us
P3P                                               13.81 us
RANSAC essential on those matches                 12.82 ms
SGM 320x240x64, 8 paths                          280.78 ms
TV-L1 flow 160x120                               505.20 ms
Lucas-Kanade affine, 300 points                   43.78 ms
direct odometry 320x240                           49.26 ms
  bundle: 20 views, 2000 points, 22352 observations
bundle adjustment, 10 iterations                 521.98 ms
graph-cut segmentation 320x240, 3 rounds        2187.40 ms
SLIC 320x240, 200 regions                         48.09 ms
```

## Limitations

- Images are synthetic by design. Textures are value noise, light is fixed to the world, and surfaces are planes and spheres without reflections. Numbers from here say nothing about performance on photographs.
- Everything is portable scalar code with at most four threads. It is not meant to compete with vectorised libraries.
- Structure from motion expects known intrinsics and matches all pairs, which suits tens of images. Its pose graph and panorama solvers use dense normal equations.
- The reduced camera system keeps the order in which the views were given. There is no fill-reducing ordering.
- Calibration tests cover targets that fill much of the frame. With weak coverage the high-order radial terms are poorly determined, and the covariance says so.
- The checkerboard detector needs the full board and has no occlusion handling. Square boards and boards with an even square sum have a symmetry it cannot resolve.
- Marker detection was tested on frames of roughly 60 to 140 px per side, tilted up to 45 degrees per axis.
- The stereo command expects rectified pinhole images. Rectification is in the library but has no command. PatchMatch, TSDF fusion, ICP, tracking, odometry, snakes, Poisson blending and seam carving are also library-only.
- PNG input is reduced to 8 bits. Gamma and colour profiles are ignored.
- The web page uses smaller images than the engine, and its marker card takes the corners as known.

## Licence

MIT, see [LICENSE](LICENSE).
