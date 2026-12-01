# Methods

Notes on what each part computes, in the order data flows through it. File names are under `src/`.

## Conventions

A pose maps world to camera, `x_cam = R X + t`. Pixel centres are at integer coordinates, x to the right and y down. Two views obey `x2ᵀ F x1 = 0`, `E = [t]× R`. Rotations are updated on the left, `R ← exp(ω) R`.

## Numerics (`core/`)

- SVD by one-sided Jacobi, after a Householder reduction for tall input. Symmetric eigenproblems by cyclic Jacobi. Least squares by Householder QR.
- Real polynomial roots in two unrelated ways: Sturm chains with bisection, and recursion on the derivative, whose roots separate the roots of the polynomial. The five-point solver uses both and compares them.
- Forward-mode dual numbers are the reference for every analytic Jacobian; they are themselves compared with complex-step derivatives.
- Random numbers are xoshiro256** seeded by SplitMix64. Parallel loops partition rows statically and write only their own row, so the thread count never changes a result.

## Images (`image/`)

- `zip.cpp`: inflate with canonical code counting; deflate with hash chains, lazy matching and length-limited Huffman codes from package-merge.
- `png.cpp`: reads every colour type, bit depths 1 to 16 (16-bit samples are reduced to 8), palettes with transparency, and Adam7; writes 8-bit grey, RGB and RGBA with the minimum-sum filter choice.
- `filter.cpp`: the recursive Gaussian is third order (van Vliet, Young and Verbeek). Its poles are scaled by bisection until the impulse-response variance equals σ². Warps read a pyramid level chosen from the Jacobian of the map at each pixel, so minification does not alias.
- `shape.cpp`: van Herk morphology, the exact Euclidean distance transform of Felzenszwalb and Huttenlocher, union-find components, Canny, Hough, and MSER on the component tree. A region that does not change over a range of grey levels is scored at the steadiest level of that range.

## Renderer (`render/`)

Rays are cast through the true lens model (the distortion is inverted by Newton's method), so an image of any lens is exact rather than a warp of another image. Depth is the z of the hit behind the pixel centre. Colour averages a grid of rays. Motion blur averages complete renders along a list of poses. Noise is Gaussian, seeded per row.

## Features (`features/`)

- Corners: smaller eigenvalue of the structure tensor, or FAST-9 scored by the largest threshold that still fires. Refinement solves for the point most orthogonal to the gradients around it (Förstner).
- DoG: three scales per octave on a doubled image, quadratic refinement in x, y and scale, rejection of low contrast and edges, gradient histograms with square-root (Hellinger) normalisation.
- Binary: FAST corners on a 1.2 pyramid, orientation from the intensity centroid, 256 tests from a fixed random pattern.
- KD forest: best-bin-first over several randomised trees with one queue and one set of visited points. The distance bound accumulates per dimension, so a dimension split twice is not counted twice. With an unlimited budget one tree gives the exact answer.
- LSH: bit sampling with multi-probe keys.

## Geometry (`geom/`)

- Homography DLT and eight-point fundamental matrix with Hartley normalisation; Gauss-Newton or Levenberg-Marquardt polishing on transfer or Sampson error. The fundamental matrix is refined as `U diag(1, s, 0) Vᵀ`, seven parameters, so rank two holds throughout.
- Seven points: the cubic `det(t F1 + F2)`, with the root at infinity.
- Five points (Nistér): ten cubics, Gauss-Jordan elimination, a 3 × 3 polynomial matrix in z, its degree-ten determinant. Each root is polished on the original cubics. When the two root finders disagree, the count is odd, or a root fails its check, the null-space basis is rotated and the union is kept.
- P3P: Grunert's quartic. Every root is completed with every consistent second depth, and the three depths are polished by Newton's method on the law-of-cosines equations.
- PnP: the cost of SQPnP with the translation eliminated, minimised on SO(3) from eighteen eigenvector starts and twelve random ones with second-order steps. All minima in front of the camera are returned, best first.
- Triangulation: linear, Hartley and Sturm's optimal correction (a degree-six polynomial), and Gauss-Newton for many views.
- RANSAC: MSAC scoring, PROSAC ordering, local optimisation with inner samples and a shrinking threshold, and the stopping rule for sampling without replacement.
- Degeneracy: when one homography explains half of the inliers of F, F is rebuilt from the plane and pairs of off-plane matches. With too little off-plane support the scene is reported as planar, and only H is returned as trustworthy.

## Calibration (`calib/`)

Closed-form focal lengths from the image of the absolute conic, several focal starts, then Levenberg-Marquardt over intrinsics and poses with analytic Jacobians. The covariance is `σ² (JᵀJ)⁻¹`, with σ from the residuals. If that matrix is singular the calibration is refused.

Checkerboards: corners that show four alternating sectors on a small circle, then growth of a grid by local prediction. Boards with an odd number of squares along the two sides together have no half-turn ambiguity.

Markers: 64 codes of 36 bits at mutual distance 11 over all quarter turns. The detector fits quadrilaterals to dark components, refines each side on the gradient ridge, and samples the cells through the homography. It accepts at most four wrong bits, because random texture also reaches the decoder; `decodeMarker` itself corrects five.

## Reconstruction (`sfm/`, `dense/`)

- Bundle adjustment: points are eliminated with the Schur complement, and the reduced system is stored and factored in a row envelope. Robust losses are applied by iterative reweighting. The gauge is either fixed (first pose, and the largest component of the baseline to the second) or left free under damping. Covariances come from the inverse of the reduced system, or its pseudo-inverse without the seven gauge directions.
- Rotation averaging: spanning tree, then reweighted least squares in the Lie algebra, L1 weights first and Geman-McClure after.
- Pose graphs: SE(3) residuals with numeric Jacobians and a dense solver.
- Incremental SfM: tracks by union-find, an initial pair scored by inliers, non-planarity and parallax, PnP registration, triangulation, bundle adjustment after every image, outlier filtering.
- Stereo: 9 × 7 census, eight-path semi-global matching with an edge-adaptive second penalty, V-shaped subpixel fit, uniqueness and left-right checks.
- PatchMatch: slanted planes, red-black propagation (neighbours of the other colour only, so it is parallel and deterministic), random refinement, bilaterally weighted ZNCC over the better half of the views.
- Fusion: truncated signed distances, and marching cubes with a generated table. Contours are traced on each cube face with one rule for ambiguous faces, so neighbouring cells agree and the surface has no cracks.
- ICP: point to plane with Tukey weights scaled by the median absolute residual.

## Motion (`motion/`)

Inverse compositional Lucas-Kanade (translation or affine), TV-L1 flow with a median filter between warps, direct RGB-D odometry with inverse compositional Huber-weighted steps, a three-component Gaussian mixture per pixel for background subtraction, and a tracker of constant-velocity Kalman filters associated by the Hungarian method.

## Energies (`energy/`)

Dinic's max-flow with an explicit stack; exact two-label cuts; alpha expansion for metric costs; stroke segmentation with colour histograms; mean shift; SLIC with connected labels; snakes with a semi-implicit step; Poisson blending by conjugate gradients; seam carving; panoramas with bundle-adjusted rotations, a shared focal length and multiband blending.

## How it is checked

| What | Against |
| --- | --- |
| Minimal solvers | thousands of random configurations with known answers, and dense numeric searches that know nothing of the algebra |
| Jacobians | dual numbers; dual numbers against complex steps |
| Calibration and bundle covariance | chi-square of the parameter error over repeated noise |
| Schur complement step | a dense QR solve of the same damped system |
| Gauge | the same problem under random similarities, and fixed against free |
| Max-flow, alpha expansion, Hungarian, seams | exhaustive enumeration |
| KD tree, distance transform, morphology, components | linear scans and flood fill |
| Stereo, flow, odometry, depth | exact values from the renderer |
| PNG, solvers, markers, depth | `tools/oracle.py`, which shares no code with the engine |
| The tests themselves | `tools/mutants.py`, 35 planted bugs |
| Parsers | `tools/fuzz.cpp` under the sanitizers |
| TypeScript engine | the C++ binary, case by case |
