# apriltag3-ffs-RANSAC-vs-plain-apriltag3-PnP
detailed test and analysis result comparison of apriltag3 pose estimation using traditional PnP vs the latest Fast-foundation stereo coupled with RANSAC


# AprilTag3 + Fast-FoundationStereo + RANSAC plane vs plain AprilTag3 PnP (D405 test)

Domain: AccuPick Pro, Recognition
Audience: Internal
Document Type: Test
Lifecycle: In Review

<aside>
🎯

Question: does a tag pose built from AprilTag3's 2D detection + a Fast-FoundationStereo (FFS) point cloud of the tag + a RANSAC plane beat the plain AprilTag3 PnP pose (what sensor_service does) by enough to justify the GPU cycle time (~100 ms vs 2 ms)?

Short answer: **yes for a single fronto-parallel tag (2-3x tighter rotation, 2x tighter z, no IPPE flip, no single-tag z bias), no once the target is tilted past ~6-10 deg or spans the image (grid)**. A fused PnP + plane pose with inverse-variance weights from the PnP covariance is the version to ship if the GPU time is spent anyway: best of both at every tilt measured, never more than 6 % behind the better input in rotation.

</aside>

# Setup

- Camera: Intel RealSense D405, passive IR stereo (no projector), baseline 17.93 mm, IR1 + IR2 Y8 848x480 + onboard Z16 depth. Scene fairly dark (IR mean 47).
- Targets at ~400-470 mm: (1) single 80.1 mm tag36h11 id 4 (~74 px), (2) 2x2 AprilGrid of 40.25 mm tags, gap 10.15 mm (~37 px tags, ~90 mm extent), (3) 2x2 AprilGrid of 30.15 mm tags, gap 9.15 mm (~27 px tags).
- Static scene, 200 frames per run, 34 runs: flat x3 and 5 / 12 / 22 / 24 deg for targets 1+2 (same sheet) at ~465 mm, flat and 4 / 9.5 / 17 / 20 / 24 deg for target 3 (17 and 24 deg captured again with all four tags, see Detection failure), targets 1+2 flat at ~300 mm, and target 2 alone centred at ~300 mm, flat and at ~7.5 / 12.5 / 21 / 23 deg, target 1 alone centred at ~250-290 mm, 7 / 12.5 / 20 / 24 deg, target 3 centred at ~230-300 mm, flat, 5 / 11 / 16 / 20 / 24 deg, and targets 3, 1 and 2 flat at ~220 mm.
- AprilTag3 settings = sensor_service: tag36h11, quad_decimate 2, refine_edges, -0.5 px pixel-centre shift. Detector, board models and PnP (IPPE_SQUARE / IPPE + LM) imported from the benchmark repo (`../benchmark/bench`).
- FFS: rs_stereo_pose TensorRT fp16 engine, 864x480, run from Python (tensorrt 10.7 + cuda-python 12), same preprocessing as the C++ node. Depth Z = fx·B/d.
- GPU: RTX 3080 Laptop. Code: `/home/ashutosh/repos/ApriltagFFS_Test` ([README.md](http://README.md) has every table; `results/summary.md` has all 34 runs x boards x 4 methods; `results/tilt_overview.png` has frame 0 of every run with the detected quads).

# Pipeline

```
IR1 (Y8 848x480) --> AprilTag3 (sensor_service settings) --> quad(s)
        |                                            |
        +--> (A) IPPE_SQUARE / IPPE + LM PnP --------+--> pose A  (2 ms)
IR1 + IR2 --> Fast-FoundationStereo TensorRT fp16 (92 ms) --> disparity --> Z = fx*B/d
        |                                            |
        +--> points inside the quad --> RANSAC + SVD plane --> normal, 3D corners (ray ^ plane)
             --> affine fit board xy -> plane --> pose B  (~100 ms total)
RealSense onboard depth (Z16) --> same plane step --> pose C  (control: cheap depth)
pose A + pose B --> inverse-variance fusion of normal and z --> pose D
```

- **A, apriltag3_pnp**: the baseline, what sensor_service does.
- **B, ffs_plane**: ROI = convex hull of the detected corners, back-projected FFS points, RANSAC (3-point hypotheses, 4 mm threshold, 100 iterations) + SVD refinement, normal toward the camera. Pose: corner rays intersected with the plane, affine fit of the board's xy to those 3D corners gives in-plane axes and origin (works for a single tag and for a grid).
- **C, rs_asic_plane**: same plane step on the D405's own depth. Control only.
- **D, fused_pnp_ffs**: normal and z = inverse-variance mean of A and B; x/y/yaw from the corners. PnP sigma from its own first-order covariance sigma_px² (JᵀJ)⁻¹ (target extent, corner count and tilt enter through the Jacobian), with corner noise sigma_px(tilt, tag side px) = 0.040 → 0.022 px (half the fall for 37 px tags) and a near-flat floor in quadrature keyed to the target's image extent (0.2° up to 110 px, zero from 150 px, reach 3-9°); z floor for lone tags below 110 px only. Plane sigma from the range model 0.226° × (z/465 mm)^0.80 × (N/5600)^-0.56 and 0.128 mm × (z/465 mm)^2.18, evaluated per frame from the plane's z and inlier count N (see the range-aware section). The previous 465 mm-constant model (0.2° / 0.14 mm) runs alongside as `fused_cov465`. All constants are D405-IR measurements.

# Results

Metrics: jitter = std over the 200 frames of a static scene; rot dev = median / p95 angle to the mean rotation; tilt = angle between board normal and optical axis; z = board origin depth in the camera frame. Colour code in the tables: **green bold** = the best of the compared methods in that column (lowest jitter) or a fused gain of 10 % or more over the better input; red = the clearly worst value or a fused loss of 5 % or more.

### **Jitter vs Tilt**

![tilt_vs_jitter_rot.png](tilt_vs_jitter_rot.png)

### TIlt vs Jitter_Z

![tilt_vs_jitter_z.png](tilt_vs_jitter_z.png)

## Single 80.1 mm tag, fronto-parallel (the case that matters)

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt std (deg) | tilt dir std (deg) | z mean (mm) | cycle (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| A PnP, run1 | 0.024 0.015 0.354 | 0.345 / 1.256 | 0.264 | 37.2 | 464.36 | **2.1** |
| A PnP, run2 | 0.024 0.012 0.283 | 0.255 / 1.303 | 0.205 | 28.6 | 464.42 | **2.1** |
| B FFS plane, run1 | **0.037 0.018 0.138** | **0.171 / 0.386** | **0.171** | **6.8** | 466.98 | ~100 |
| B FFS plane, run2 | **0.030 0.018 0.146** | **0.189 / 0.371** | **0.178** | **7.1** | 466.93 | ~100 |
| C ASIC depth plane | 0.41 0.52 3.0 | 6.7 / 18.8 | 5.9 | 114 | 468.2 | 4 |
| D fused, run1 / run2 | **z 0.117 / 0.124** | **0.154 / 0.43 ; 0.161 / 0.41** | 0.19 / 0.17 | **6.8 / 6.9** | 466.5 / 466.5 | ~100 |
1. **Rotation 2-3x tighter with FFS** (0.17-0.19 vs 0.26-0.35 deg median, 0.39 vs 1.3 deg p95) and the lean direction becomes observable (7 deg vs 29-37 deg): a fronto-parallel single tag's normal is nearly unobservable for PnP, the plane normal from ~5600 depth points does not care about the viewing angle.
2. **z jitter 2-2.5x tighter** (0.14 vs 0.28-0.35 mm); x/y identical (both from the 2D corners).
3. **Absolute z: PnP and plane disagree by 2.5 mm and the plane agrees with the grid.** The single tag's AprilTag3 corners on rectified IR sit ~0.2 px outside the black edge (implied edge 80.55 mm, +0.56 %), which PnP turns into a -0.55 % z bias; the plane z does not depend on the tag size.
4. **Run 3 showed the IPPE two-fold ambiguity**: PnP tilt bimodal (181 frames at 2.5-3.5 deg, 19 at 1-2 deg, p95 1.22 deg), the plane tilt unimodal 1.0 ± 0.2 deg. Across five flat runs and three boards the FFS plane read this sheet at 1.00-1.04 deg every time; PnP read 1.0-3.0 deg depending on run and board.
5. The onboard ASIC depth is useless for this (3 mm z, 7 deg rotation jitter); the gain comes from the learned stereo, not from "using depth". RANSAC threshold 2-10 mm, 50-200 iterations and ROI margin barely matter (every FFS point is an inlier, 0.2 mm RMS).

## Tilt series: rotation jitter median (deg) and z std (mm), fused gain vs the better input

**Tag 80 mm (74 px)**

| run | rot PnP (deg) | rot plane (deg) | rot fused (deg) | rot gain (%) | z PnP (mm) | z plane (mm) | z fused (mm) | z gain (%) | plane share (0-1) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat 1 | 0.345 | 0.171 | **0.154** | +9 % | 0.354 | 0.138 | **0.117** | **+15 %** | 0.67 |
| flat 2 | 0.255 | 0.189 | **0.161** | **+15 %** | 0.283 | 0.146 | **0.124** | **+15 %** | 0.67 |
| flat 3 | 0.178 | 0.180 | **0.141** | **+21 %** | **0.070** | 0.144 | 0.121 | -73 % | 0.54 |
| 5 deg | 0.199 | 0.229 | **0.147** | **+26 %** | 0.127 | 0.150 | **0.103** | **+19 %** | 0.37 |
| 12 deg | 0.116 | 0.227 | **0.105** | +10 % | 0.157 | 0.138 | **0.102** | **+26 %** | 0.15 |
| 22 deg | **0.053** | 0.242 | 0.054 | -3 % | 0.121 | 0.140 | **0.095** | **+21 %** | 0.07 |
| 24 deg | 0.050 | 0.228 | **0.049** | +2 % | **0.076** | 0.140 | 0.081 | -7 % | 0.07 |

**Grid 40 mm (37 px tags, ~90 mm extent)**

| run | rot PnP (deg) | rot plane (deg) | rot fused (deg) | rot gain (%) | z PnP (mm) | z plane (mm) | z fused (mm) | z gain (%) | plane share (0-1) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat 1 | 0.193 | 0.173 | **0.131** | **+24 %** | 0.105 | 0.120 | **0.084** | **+20 %** | 0.50 |
| flat 2 | 0.195 | 0.182 | **0.127** | **+30 %** | 0.117 | 0.111 | **0.083** | **+25 %** | 0.50 |
| flat 3 | 0.217 | 0.184 | **0.146** | **+21 %** | 0.090 | 0.091 | **0.064** | **+29 %** | 0.47 |
| 5 deg | **0.070** | 0.188 | 0.074 | -6 % | 0.082 | 0.119 | **0.067** | **+19 %** | 0.23 |
| 12 deg | 0.092 | 0.198 | **0.083** | +10 % | 0.191 | **0.099** | 0.112 | -14 % | 0.12 |
| 22 deg | 0.054 | 0.197 | **0.051** | +5 % | 0.063 | 0.097 | **0.055** | **+13 %** | 0.07 |
| 24 deg | **0.026** | 0.177 | **0.026** | +3 % | **0.060** | 0.104 | **0.060** | -1 % | 0.06 |

**Grid 30 mm (27 px tags)**

| run | rot PnP (deg) | rot plane (deg) | rot fused (deg) | rot gain (%) | z PnP (mm) | z plane (mm) | z fused (mm) | z gain (%) | plane share (0-1) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat | 0.304 | 0.247 | **0.203** | **+18 %** | 0.138 | 0.109 | **0.079** | **+28 %** | 0.53 |
| 4 deg | 0.390 | 0.295 | **0.194** | **+34 %** | 0.183 | 0.109 | **0.095** | **+13 %** | 0.49 |
| 9.5 deg | **0.090** | 0.258 | 0.093 | -3 % | 0.132 | 0.088 | **0.076** | **+14 %** | 0.17 |
| 17 deg (4 tags) | 0.126 | 0.238 | **0.118** | +6 % | 0.278 | **0.098** | 0.124 | -26 % | 0.09 |
| 20 deg | **0.065** | 0.224 | 0.068 | -5 % | 0.136 | 0.094 | **0.081** | **+14 %** | 0.07 |
| 24 deg (4 tags) | 0.065 | 0.243 | **0.062** | +4 % | 0.181 | 0.103 | **0.092** | **+10 %** | 0.06 |
| 17 deg (3 of 4 tags, first capture) | 0.087 | 0.253 | **0.082** | +5 % | 0.097 | 0.097 | **0.071** | **+26 %** | 0.11 |
| 24 deg (3 of 4 tags, first capture) | 0.071 | 0.198 | **0.067** | +6 % | 0.196 | 0.091 | **0.080** | **+12 %** | 0.07 |
1. **The FFS plane is flat at ~0.17-0.26 deg / 0.09-0.15 mm whatever the tilt, board or tag size** (it only sees ROI area). Its frame-to-frame wobble is the network's temporal noise, not the RANSAC: every frame is spatially flat (0.2 mm RMS, 100 % inliers) and the sweeps over threshold / iterations / margin change nothing.
2. **PnP falls as ~1/tan(tilt)**: 0.35 deg flat → 0.05 deg at 24 deg for the single tag. Crossover PnP = plane at ~5-6 deg for the 80 mm tag, slightly later for 27 px tags (PnP still 0.39 deg at 4 deg). Past ~12 deg PnP is 2x ahead, at 22-24 deg 4-5x.
3. **The grid PnP is already tight** (four tags over 90 mm): the plane brings nothing in rotation at any tilt, only the fused z gains.
4. **Fused**: rotation +12 % mean over the 14 tag/grid-40 cells, +13 to +32 % flat and at the crossover on all three boards, within ±8 % of the PnP where PnP is strong, worst cell -6 % (grid 40, 5 deg). z: +4 to +30 % in 16 of 20 cells; the losses are runs where the PnP z was anomalous against every other run (tag flat 3: 0.070 mm, half of any other flat value; grid 40 at 12 deg: 0.191 mm, 2-3x its neighbours), grid 30 at 24 deg (-10 %) and the grid 30 17 deg 4-tag run (-62 %, see point 6). On the 30 mm board the plane z beats the PnP z at every tilt.
5. **Systematic tilt disagreement** PnP vs plane: 0.1-1.6 deg (plane reads less tilt at 12-24 deg on the sheet with the 80 mm tag, more on the 30 mm board), growing with tilt. The two boards on the same sheet also disagree within each method, so part of it is the paper; which method is right is undecided without a fixture. Plane z sits 1.5-2.6 mm behind the single-tag PnP in every run (the edge bias above) and within 0.4 mm of the grid PnP.
6. **Corner noise of 27 px tags varies ~2x between captures at the same tilt.** The clean 17 deg run (4 tags) has a noisier PnP than the earlier 3-tag capture of the same tilt (0.126 vs 0.087 deg, z 0.278 vs 0.097 mm). Not drift (first/second-half z agree to 0.01 mm, plane steady) and not the tag count (every 3-tag subset of the new run gives 0.10-0.17 deg): the per-corner std over 200 frames is 0.052-0.055 px on three of its tags against 0.020-0.045 px in every other run of this board (sub-pixel phase of the edges on the decimated grid is the likely cause, not verified). The fusion model uses fixed corner-noise constants, predicted the PnP at 0.070 deg / 0.127 mm, and so gave the plane only 11 % / 45 % share: the fused z (0.159) lands between PnP and plane instead of at the plane. A per-frame corner-noise estimate (e.g. from the detector's own line-fit residuals) would fix this.

## Detection failure at quad_decimate 2: 3 of 4 tags in the first 17 deg and the first two 24 deg captures

In the first 17 deg capture and the first two 24 deg captures of the 30 mm grid one tag (id 2, then id 0) was missing in all 200 frames at sensor_service's quad_decimate 2, while decimate 1 found all four with hamming 0 and the same decision margin (22-26) as the others. So the quad was never formed; decoding was fine.

- **Cause**: a saturated IR specular highlight on the glossy sheet 6-16 px from the tag's corner (86 px at ≥ 200, peak 255, in a 21 / 88 black / white image). AprilTag3 thresholds with per-4x4-tile min/max taken over the 3x3 tile neighbourhood. At decimate 2 one tile is 8 image px, so the highlight raises the local threshold to (21 + 255) / 2 = 138 up to 24 px away, above the tag white (85), and the tag's white quiet zone is classified black: 19 % of its quiet-zone pixels at decimate 2 vs 4 % at decimate 1 (12 px reach) and 0 % for the other three tags.
- **Confirmations on the same frames, all at decimate 2**: paint the highlight grey → 4/4; crop that excludes it → 4/4; digital gain x2 → 4/4 in 200/200 frames (gain 1.5 is not enough); quad_sigma blur or decimate 1.5 do not help.
- **Clean runs**: after the sheet was moved so the highlight left the tag neighbourhood (0 saturated pixels), the 24 deg and 17 deg captures detected 4/4 in every frame; their numbers are the "(4 tags)" rows above, the 3-tag captures are kept below them. At 24 deg the PnP tightened from 0.071 / 0.085 deg (3 tags) to 0.065 deg and from 0.196 / 0.290 mm z to 0.181 mm; a decimate-1 rerun of the 3-tag frames gave PnP 0.046 deg / 0.072 mm z, so the 27 px tags' foreshortened edges at decimate 2 are what limits the PnP depth at 24 deg, not the missing tag alone. At 17 deg the 4-tag capture came out noisier than the 3-tag one for a different reason (corner noise, point 6 above). The plane did not change in either case.
- **Practical reading**: on this dark passive-IR image (tag white ~85), 27 px tags at decimate 2 lose a tag to any nearby specular highlight. Raising IR exposure/gain or using decimate 1 (detect 2 → 8 ms) removes the failure.

## Same sheet at ~300 mm (2026-11-11): 80.1 mm tag at 114 px, 40 mm grid at 57 px

The sheet of the first series moved from ~465 mm to 301 mm, flat (PnP tilt 0.8 deg), 200 frames, no saturated pixels, same detector / plane / fusion settings.

**Single 80.1 mm tag (114 px)**

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | **0.024 0.011 0.029** | 0.250 / 0.426 | 0.83 / 0.210 | 12.1 | 301.38 |
| B FFS plane | 0.009 0.012 0.059 | 0.102 / 0.216 | 0.33 / 0.091 | 16.1 | 302.18 |
| C ASIC depth plane | 0.25 0.28 1.33 | 3.38 / 7.34 | 3.6 / 2.0 | 104 | 303.4 |
| D fused (plane share 0.84 / z 0.67) | 0.014 0.009 0.043 | **0.097 / 0.203** | **0.36 / 0.077** | 15.1 | 301.92 |
| D fused, tilt-only model (share 0.69) | 0.014 0.009 0.042 | 0.107 / 0.202 | 0.42 / 0.079 | 13.9 | 301.93 |

**2x2 grid of 40.25 mm tags (57 px)**

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | 0.028 0.008 0.073 | **0.049 / 0.098** | **0.42 / 0.027** | 6.7 | 303.53 |
| B FFS plane | **0.016 0.009 0.033** | 0.087 / 0.172 | 0.64 / 0.062 | 6.7 | 301.56 |
| C ASIC depth plane | 0.21 0.05 0.47 | 1.13 / 2.29 | 1.4 / 0.7 | 61 | 303.0 |
| D fused (plane share 0.65 / z 0.60) | 0.017 0.008 0.036 | 0.061 / 0.113 | 0.56 / 0.042 | 5.2 | 302.34 |

Plane RMS 0.11-0.12 mm on 13 000-16 600 points, 100 % inliers; implied tag edge 80.32 mm (+0.27 %, was +0.56 % at 465 mm). Corner noise 0.036 px on the 114 px tag, 0.03-0.05 px on the 57 px grid tags, the same as at 465 mm: the PnP gains come from the longer lever arm only.

Against the flat runs at 465 mm (tag: PnP 0.26-0.35 deg / 0.28-0.35 mm, plane 0.17-0.19 deg / 0.14 mm; grid: PnP 0.19-0.22 deg / 0.11 mm, plane 0.17-0.18 deg / 0.11-0.12 mm):

1. **FFS plane 1.7-2x better in both** (tag 0.102 deg / 0.059 mm; grid 0.087 deg / 0.033 mm). z jitter scales with z² as stereo depth noise should (0.14 x (300/465)² = 0.058 mm, measured 0.059).
2. **Single-tag PnP: rotation 1.4x better (0.25 deg), z 10x better (0.029 mm).** The near-flat IPPE scale/tilt trade-off that inflated the 74 px tag's z jitter at 465 mm is gone at 114 px. The tilt is still poorly observed (0.21 deg std, direction scattered over 12 deg).
3. **Grid PnP rotation 4x better (0.049 deg)**, now below the plane; its z (0.073 mm) is 2x worse than the plane.
4. **Ranking at 300 mm, flat**: single-tag rotation → plane (2.5x better than PnP); single-tag z → PnP (2x); grid rotation → PnP (1.8x); grid z → plane (2.2x). The 0.10 deg single-tag plane normal is the tightest fronto-parallel normal in the whole series.
5. **The fused pose is mis-weighted here** (tag rotation -47 % against the plane, tag z -33 % against the PnP, grid z -85 % against the plane): every fusion constant (plane 0.2 deg / 0.14 mm, corner-noise and near-flat floors) was measured at 465 mm with 74 / 37 px tags, so the model thinks the plane is 2x worse than it is and the single-tag PnP z 3x worse than it is. Fix to make: scale the plane sigma with range (z² for depth, ~z for the normal) and tie the near-flat z floor to the tag's image size; one more distance is needed to pin the exponents.
6. ASIC depth is worse than at 465 mm (3.4 deg / 1.3 mm), closer than the D405's comfortable range on a dark passive scene.

## 40 mm grid alone, centred, ~300 mm (2026-11-11): one target, pose at the grid centre

The 80 mm tag removed, the 2x2 grid of 40.25 mm tags flat (PnP tilt 1.0 deg) at the image centre, 303 mm, tags 57 px, 200 frames, no saturated pixels. The grid is treated as one target with its pose at the grid centre; the four tags solved alone are only a side check.

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | 0.006 0.006 0.050 | 0.088 / 0.175 | 0.98 / 0.078 | 4.3 | 303.01 |
| B FFS plane | 0.006 0.008 0.046 | 0.083 / 0.156 | 0.41 / 0.066 | 9.2 | 302.68 |
| C ASIC depth plane | 0.052 0.049 0.446 | 0.94 / 2.15 | 1.40 / 0.72 | 52 | 304.2 |
| D fused (plane share 0.68 / z 0.45) | **0.005 0.006 0.033** | **0.064 / 0.115** | **0.58 / 0.053** | 4.8 | 302.86 |

The grid is one target: the four tags are solved together (16 corners), the pose is that of the grid centre. Fused gain against the better input: +16 % rotation median, +23 % p95, +4 % z.

Side check, each 40 mm tag solved alone (4 corners, its own centre; full tables in `results/d405_300_g40/results.md`): PnP 0.158 / 0.431 / 0.859 / 0.391 deg median (p95 0.32-1.73), z std 0.07-0.23 mm, tilts 0.9 / 0.9 / 1.2 / 2.2 deg; FFS plane 0.131-0.163 deg (p95 0.25-0.30), z 0.062-0.069 mm, tilts 0.36-0.70 deg; fused 0.114-0.205 deg, z 0.057-0.069 mm with plane shares 0.70-0.82.

Plane: RMS 0.10-0.11 mm, 3 350 points per tag ROI (16 600 for the grid), 100 % inliers; implied edge 40.22-40.36 mm (calipers 40.25).

1. **A single 57 px tag, fronto-parallel, is where the PnP normal breaks down and the plane does not.** The four tags lie on one sheet, yet their PnP tilts read 0.9 / 0.9 / 1.2 / 2.2 deg with 0.13-0.85 deg jitter, p95 rotation dev 0.3-1.7 deg and the lean direction scattered over 9-46 deg: tag 2 is bimodal (modes at ≈1.0 and ≈2.7 deg), tag 0's direction is unobservable (124 deg std), tag 3 sits 1.6 deg from the others. The FFS plane of each tag ROI reads 0.36-0.70 deg with 0.10-0.12 deg jitter and p95 0.25-0.30 deg: 3-6x tighter in the median, 4-6x in the tail, and all four ROIs agree with the grid plane (0.41 deg). z: plane 0.062-0.069 mm, PnP 0.07-0.23 mm (3x).
2. **Against the 80 mm tag**: at 465 mm (74 px) single-tag PnP 0.26-0.35 deg / 0.28-0.35 mm, plane 0.17-0.19 deg / 0.14 mm; at 300 mm (114 px) PnP 0.25 deg / 0.029 mm, plane 0.10 deg / 0.059 mm. The 57 px square at 300 mm is worse for PnP than the 74 px square at 465 mm while its plane is better: the plane only cares about range and ROI area, the PnP normal about the square's size in pixels. Plane / PnP ratio for a lone fronto-parallel tag: 2-3x at 74 px, 2.5x at 114 px, 3-6x at 57 px.
3. **Grid, centred**: PnP 0.088 deg (0.049 in the off-centre 300 mm run an hour earlier, the same run-to-run corner-noise variation as on the 30 mm board), plane 0.083, fused 0.069 / 0.121 p95 (+16 % / +23 %); z 0.050 / 0.046 / 0.044. Grid PnP tilt 0.98 ± 0.08 vs plane 0.41 ± 0.07: the same 0.5 deg systematic gap as in every flat run of this sheet.
4. **Fused on the single tags**: 0.114-0.205 deg, better than PnP on every tag (1.4-4x) but behind the plane on three of four, with plane shares of 0.70-0.82. Same cause as in the 300 mm run above: the plane constants are 465 mm values, so the model keeps 20-30 % of a PnP that is bimodal. A range-scaled plane sigma would put the share near 0.9 and the fused pose on the plane.

### 40 mm grid tilted ~7.5 deg at ~290 mm (2026-11-11)

Same grid, same place, leaned ~7.5 deg about the horizontal axis, 288 mm, tags ~57 px, 4/4 tags in all 200 frames, no saturated pixels. One target, pose at the grid centre.

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | 0.004 0.004 0.021 | 0.036 / 0.079 | **7.48 / 0.027** | 0.25 | 288.27 |
| B FFS plane | 0.004 0.005 0.033 | 0.077 / 0.161 | 6.98 / 0.071 | 0.49 | 287.82 |
| C ASIC depth plane | 0.045 0.052 0.395 | 0.88 / 1.91 | 7.98 / 0.84 | 5.1 | 288.6 |
| D fused (plane share 0.34 / z 0.38) | **0.003 0.004 0.018** | **0.035 / 0.073** | 7.31 / 0.031 | 0.23 | 288.10 |

Plane RMS 0.126 mm on 18 200 points, 100 % inliers, implied edge 40.28 mm. Fused gain against the better input: +8 % rotation median, +9 % p95, +5 % z.

1. **At 7.5 deg the grid PnP is already past the crossover**: 0.036 deg against the plane's 0.077, z 0.021 vs 0.033 mm. Against the flat capture of the same grid at the same range (0.088 / 0.083 deg, 0.050 / 0.046 mm) the PnP tightened 2.4x in rotation and z, the plane stayed where it was, as in every tilt series so far.
2. **Fused tracks the PnP** (share 0.06) and still gains 5-9 %: the model put the PnP at 0.052 deg / 0.035 mm (measured 0.036 / 0.021), 1.5x pessimistic, same direction as at 465 mm past the crossover.
3. Tilt readings: PnP 7.48, plane 6.98 deg, 0.5 deg apart (plane less, as on this sheet at 465 mm at 12-24 deg); z 0.45 mm apart (plane closer), implied edge 40.28 mm against 40.25 by calipers.
4. **Grid of 40 mm tags at 300 mm, summary**: flat, PnP = plane and fused +16 %; 7.5 deg, PnP 2x ahead and fused +8 %; the FFS stage buys nothing for this target once it is tilted, as at 465 mm.

### 40 mm grid tilted ~12.5 deg at ~280 mm (2026-11-11)

Leaned further about the same axis, 278 mm, 4/4 tags in all 200 frames, no saturated pixels.

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | 0.003 0.004 0.019 | 0.041 / 0.112 | 12.44 / 0.046 | 0.17 | 278.13 |
| B FFS plane | 0.005 0.008 0.030 | 0.071 / 0.144 | 11.62 / 0.061 | 0.29 | 277.55 |
| C ASIC depth plane | 0.050 0.050 0.357 | 0.87 / 1.75 | 11.8 / 0.76 | 3.4 | 277.7 |
| D fused (plane share 0.18 / z 0.37) | **0.003 0.005 0.016** | **0.037 / 0.092** | **12.29 / 0.037** | 0.15 | 277.92 |
| D fused, tilt-only model (share 0.20) | 0.003 0.005 0.016 | 0.037 / 0.092 | 12.28 / 0.037 | 0.14 | 278.01 |

Plane RMS 0.125 mm on 19 100 points, 100 % inliers, implied edge 40.22 mm. Fused (cov) gain: 0 % rotation median, +3 % p95, +5 % z.

### 40 mm grid tilted ~21 deg at ~260 mm (2026-11-11)

Leaned further about the same axis, 259 mm, 4/4 tags in all 200 frames, no saturated pixels.

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | 0.004 0.006 0.021 | 0.042 / 0.121 | 21.19 / 0.038 | 0.15 | 258.50 |
| B FFS plane | 0.005 0.008 0.029 | 0.063 / 0.123 | 20.91 / 0.050 | 0.14 | 257.93 |
| C ASIC depth plane | 0.059 0.045 0.402 | 0.77 / 1.69 | 20.6 / 0.67 | 1.9 | 257.4 |
| D fused (plane share 0.11 / z 0.34) | **0.003 0.006 0.017** | **0.040 / 0.108** | **21.16 / 0.035** | 0.13 | 258.30 |
| D fused, tilt-only model (share 0.07) | 0.003 0.006 0.019 | 0.040 / 0.111 | 21.17 / 0.036 | 0.14 | 258.46 |

Plane RMS 0.118 mm on 21 400 points, 100 % inliers, implied edge 40.22 mm. Fused (cov) gain: 0 % rotation, +1 % p95, +5 % z.

### 40 mm grid tilted ~23 deg at ~255 mm (2026-11-11): near-repeat of the 21 deg point

Two degrees further, 254 mm, 4/4 tags in all 200 frames, no saturated pixels.

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | 0.002 0.007 0.016 | 0.020 / 0.042 | 23.31 / 0.014 | 0.05 | 253.97 |
| B FFS plane | 0.004 0.008 0.029 | 0.059 / 0.114 | 23.09 / 0.053 | 0.11 | 253.56 |
| C ASIC depth plane | 0.054 0.052 0.379 | 0.81 / 1.75 | 23.1 / 0.74 | 1.7 | 252.7 |
| D fused (plane share 0.10 / z 0.34) | **0.003 0.007 0.015** | **0.019 / 0.040** | **23.29 / 0.014** | 0.05 | 253.83 |

Plane RMS 0.096 mm on 21 800 points, 100 % inliers, implied edge 40.18 mm. Fused gain: 0 % rotation, +2 % p95, +6 % z.

**Grid of 40 mm tags at ~300 mm, the series so far** (rotation jitter median deg, z std mm, fused gain vs the better input)

| tilt (deg), range (mm) | rot PnP / plane / fused (deg) | rot gain (%) | z PnP / plane / fused (mm) | z gain (%) | plane share (0-1) |
| --- | --- | --- | --- | --- | --- |
| flat (1 deg), 303 mm | 0.088 / 0.083 / **0.064** | **+23 %** | 0.050 / 0.046 / **0.033** | **+27 %** | 0.68 |
| 7.5 deg, 288 mm | 0.036 / 0.077 / **0.035** | +2 % | 0.021 / 0.033 / **0.018** | **+16 %** | 0.34 |
| 12.5 deg, 278 mm | 0.041 / 0.071 / **0.037** | **+11 %** | 0.019 / 0.030 / **0.016** | **+14 %** | 0.18 |
| 21 deg, 259 mm | 0.042 / 0.063 / **0.040** | +5 % | 0.021 / 0.029 / **0.017** | **+18 %** | 0.11 |
| 23 deg, 254 mm | 0.020 / 0.059 / **0.019** | +4 % | 0.016 / 0.029 / **0.015** | +5 % | 0.10 |
1. **PnP is 0.02-0.04 deg / 0.02 mm from 7.5 deg onward, and the spread between runs is corner noise, not geometry**: 0.036 / 0.041 / 0.042 / 0.020 deg at 7.5 / 12.5 / 21 / 23 deg. The 21 and 23 deg captures are nearly the same geometry, yet the PnP differs 2x; their per-corner noise over 200 frames is 0.041 px mean (tags 2 and 3 at 0.054) against 0.032 px (0.027-0.028 in the 7.5 and 12.5 deg runs). With 16 corners over 130 px the normal is pinned by 7.5 deg and what is left is the detector's run-to-run corner noise, the same ~2x swing seen on the 30 mm board. The plane sits at 0.06-0.08 deg / 0.03 mm at every tilt (it improves slightly as the board comes closer and its ROI grows: 18 000 → 21 800 points), 1.5-3x behind.
2. **The tilt-only fusion beats the covariance fusion here** (0.037 vs 0.041 deg, 0.016 vs 0.018 mm) because it keeps 20 % of the plane where the covariance model keeps 3 %: at 300 mm the plane is 2.5x better than the model's 465 mm constant, so a 20 % share of a 0.07 deg plane is worth having. Same range-scaling gap as noted for the single tag at 300 mm.
3. Tilt readings: PnP 12.44, plane 11.62 deg, 0.8 deg apart (plane less, growing with tilt as on this sheet at 465 mm: 0.5 deg at 7.5, 0.8 at 12.5); z 0.6 mm apart.

## 80 mm tag alone, centred, ~250-300 mm, tilt series (2026-11-11)

Same sheet as the 300 mm flat run, the 80.1 mm tag at the image centre (the 40 mm grid sits at the right edge and is not evaluated here). Flat reference: the 300 mm flat run above (tag at 114 px).

### 80 mm tag tilted ~24 deg at ~250 mm

Leaned 24 deg about the horizontal axis, 251 mm, tag ~133 px, 200 frames, no saturated pixels.

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | 0.008 0.008 0.034 | 0.054 / 0.119 | 24.24 / 0.038 | 0.13 | 250.94 |
| B FFS plane | 0.012 0.013 0.045 | 0.110 / 0.226 | 24.20 / 0.101 | 0.21 | 251.76 |
| C ASIC depth plane | 0.24 0.28 0.99 | 2.35 / 5.70 | 24.3 / 2.4 | 5.0 | 250.2 |
| D fused (plane share 0.21 / z 0.52) | **0.008 0.009 0.030** | **0.051 / 0.099** | **24.23 / 0.035** | 0.11 | 251.37 |

Plane RMS 0.108 mm on 17 900 points, 100 % inliers, implied edge 80.36 mm (+0.32 %). Fused gain: +4 % rotation, +4 % p95, +3 % z.

### 80 mm tag tilted ~20 deg at ~260 mm

Leaned 20 deg, 260 mm, tag ~129 px, 200 frames, no saturated pixels.

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | **0.009 0.007 0.031** | 0.065 / 0.158 | **19.74 / 0.041** | 0.22 | 260.05 |
| B FFS plane | 0.014 0.013 0.056 | 0.126 / 0.274 | 19.29 / 0.113 | 0.31 | 260.77 |
| C ASIC depth plane | 0.24 0.31 1.04 | 2.77 / 6.33 | 19.2 / 3.0 | 7.0 | 259.3 |
| D fused (plane share 0.25 / z 0.52) | 0.009 0.009 0.034 | **0.056 / 0.134** | 19.63 / 0.043 | 0.18 | 260.43 |

Plane RMS 0.107 mm on 17 000 points, 100 % inliers, implied edge 80.24 mm (+0.17 %). Fused gain: +6 % rotation, +6 % p95, +6 % z. PnP 2x ahead of the plane in rotation and 1.8x in z, as at 24 deg; tilt readings 0.45 deg apart (plane less), z 0.7 mm apart.

### 80 mm tag tilted ~12.5 deg at ~275 mm: the crossover at this range

Leaned 12.6 deg, 275 mm, tag ~124 px, 200 frames, no saturated pixels.

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | 0.011 0.010 0.059 | 0.107 / 0.219 | 12.58 / 0.083 | 0.45 | 274.63 |
| B FFS plane | 0.011 0.011 0.048 | 0.106 / 0.230 | 12.55 / 0.105 | 0.35 | 275.29 |
| C ASIC depth plane | 0.23 0.29 1.16 | 2.70 / 6.00 | 13.7 / 2.7 | 11.9 | 274.4 |
| D fused (plane share 0.34 / z 0.54) | **0.009 0.008 0.038** | **0.079 / 0.163** | **12.57 / 0.063** | 0.31 | 274.99 |
| D fused, tilt-only model (share 0.20) | 0.009 0.008 0.050 | **0.090 / 0.174** | 12.58 / 0.068 | 0.36 | 274.76 |

Plane RMS 0.121 mm on 15 600 points, 100 % inliers, implied edge 80.30 mm (+0.25 %). Fused (cov) gain: +8 % rotation, +11 % p95, -13 % z against the plane; tilt-only model +15 % / +21 % / -4 %.

### 80 mm tag tilted ~7 deg at ~287 mm: still the near-flat regime

Leaned 7 deg, 287 mm, tag ~119 px, 200 frames, no saturated pixels.

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt p5 / p50 / p95 (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | 0.022 0.030 0.094 | 0.255 / 0.479 | 7.00 / 0.277 | 6.67 / 6.90 / 7.47 | 0.65 | 286.55 |
| B FFS plane | 0.016 0.012 0.057 | 0.116 / 0.237 | **7.33 / 0.113** | 7.15 / 7.33 / 7.54 | 0.58 | 287.46 |
| C ASIC depth plane | 0.26 0.29 1.29 | 3.22 / 6.94 | 8.6 / 2.8 | - | 20 | 287.6 |
| D fused (plane share 0.64 / z 0.54) | **0.018 0.015 0.053** | **0.106 / 0.227** | 7.22 / 0.117 | - | 0.44 | 287.04 |
| D fused, tilt-only model (share 0.45) | 0.018 0.015 0.073 | 0.137 / 0.284 | 7.15 / 0.154 | - | 0.44 | 286.95 |

Plane RMS 0.111 mm on 14 500 points, 100 % inliers, implied edge 80.37 mm (+0.34 %). Fused (cov) -79 % in rotation and -49 % in z against the plane; tilt-only model -18 % / -28 %.

1. **At 7 deg the 80 mm tag's PnP is still as bad as flat** (0.255 deg, 0.250 flat): its tilt is spread over 6.7-7.5 deg in two clusters (0.25-deg histogram 43 / 79 / 24 / 48 / 6) and its lean direction over 0.65 deg; corner noise 0.045 px this run (0.032-0.036 in the 12.5 deg and flat runs), so part is a noisier capture, the rest the near-flat IPPE scale/tilt wobble that only lets go past ~10 deg at this range. The plane is 2.2x tighter in rotation and 1.6x in z and reads 7.33 ± 0.11 deg unimodally.
2. **The covariance model is 2.7x optimistic for the PnP here** (0.094 predicted, 0.255 measured): its near-flat floor decays with exp(-tilt / 3 deg) and is gone by 7 deg, right for the 74 px tag at 465 mm (5 deg: 0.199 measured, 0.171 predicted) but not for the 119 px tag at 287 mm, where the floor extends to ~10 deg. With the share at 0.18 the fused pose lands at 0.208, worse than the plane; the tilt-only model (share 0.45) at 0.137. Both the plane constant and the near-flat floor's reach need range / tag-size scaling.

**Single 80 mm tag at ~250-300 mm, the series so far** (rotation jitter median deg, z std mm)

| tilt (deg), range (mm) | rot PnP / plane / fused (deg) | rot gain (%) | z PnP / plane / fused (mm) | z gain (%) | plane share (0-1) |
| --- | --- | --- | --- | --- | --- |
| flat (0.8 deg), 301 mm, 114 px | 0.250 / 0.102 / **0.097** | +5 % | **0.029** / 0.059 / 0.043 | -46 % | 0.84 |
| 7 deg, 287 mm, 119 px | 0.255 / 0.116 / **0.106** | +8 % | 0.094 / 0.057 / **0.053** | +8 % | 0.64 |
| 12.5 deg, 275 mm, 124 px | 0.107 / 0.106 / **0.079** | **+25 %** | 0.059 / 0.048 / **0.038** | **+21 %** | 0.34 |
| 20 deg, 260 mm, 129 px | 0.065 / 0.126 / **0.056** | **+14 %** | **0.031** / 0.056 / 0.034 | -10 % | 0.25 |
| 24 deg, 251 mm, 133 px | 0.054 / 0.110 / **0.051** | +5 % | 0.034 / 0.045 / **0.030** | **+14 %** | 0.21 |
1. **The crossover moved out to ~12.5 deg at this range** (PnP 0.107 = plane 0.106 deg) from ~5-6 deg at 465 mm: the plane is 2x better at 275 mm than at 465 mm (0.106 vs 0.227 at the same tilt), the PnP is not (0.107 vs 0.116 at 12 deg; its normal jitter at a given tilt is set by corner noise over the tag's pixel extent, and 124 px vs 74 px buys only the lever arm). So the band in which the FFS plane helps a lone 80 mm tag widens from ~0-6 deg at 465 mm to ~0-12 deg at 275 mm, and inside it (7 deg) the plane is 2.2x ahead, as much as when flat. At the crossover the fusion should win ~30 %; the covariance model's 465 mm plane constant leaves it at 8 % (share 0.08) and the tilt-only model at 15 % (share 0.20), the same range-scaling gap as before.
2. **Same ranking as at 465 mm past the crossover, closer numbers.** At 24 deg the PnP is 2x ahead of the plane (0.054 vs 0.110 deg) where at 465 mm it was 4.5x (0.050 vs 0.228): the PnP rotation jitter did not change with range at this tilt (0.050 → 0.054 deg, corner-noise limited on a foreshortened quad either way) while the plane halved (0.228 → 0.110 deg, 2.5x the points). z: PnP 0.076 → 0.034 mm (2.2x, lever arm), plane 0.140 → 0.045 mm (3x, stereo depth noise with z²).
3. **Tilt readings agree at 24 deg**: PnP 24.24, plane 24.20 deg, 0.04 deg apart, against 0.2-0.9 deg of disagreement on the same sheet at 465 mm. z 0.8 mm apart (plane farther; implied edge +0.32 %, the single-tag corner bias is still there but smaller than the +0.56 % at 465 mm).
4. **Fused = PnP at 20-24 deg** (share 0.03-0.05), +3-6 %. The covariance model's PnP prediction is 1.5x optimistic here (0.037 predicted, 0.054 measured), same as the grid at 300 mm past the crossover.

## 30 mm grid at ~300 mm (2026-11-11): tags at 43 px

The 2x2 grid of 30.15 mm tags centred at 303 mm, flat (PnP tilt 1.1 deg), one target with its pose at the grid centre. 4/4 tags in all 200 frames; a small highlight elsewhere in the frame did not touch the tags.

### 30 mm grid flat at ~303 mm

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | 0.010 0.008 0.042 | 0.112 / 0.305 | 1.08 / 0.117 | 5.4 | 302.64 |
| B FFS plane | 0.009 0.008 0.047 | 0.129 / 0.281 | 0.34 / 0.096 | 22 | 302.11 |
| C ASIC depth plane | 0.030 0.033 0.428 | 1.03 / 1.98 | 1.6 / 0.67 | 44 | 304.2 |
| D fused (plane share 0.80 / z 0.58) | **0.009 0.007 0.033** | **0.109 / 0.235** | **0.38 / 0.076** | 16.1 | 302.33 |

Plane RMS 0.107 mm on 9 800 points, 100 % inliers, implied edge 30.06 mm (-0.3 %). Fused gain: +17 % rotation median, +30 % p95, +26 % z.

Against the same grid flat at 467 mm (27 px tags: PnP 0.304 / 0.652 deg, z 0.138 mm; plane 0.247 / 0.458, 0.109; fused 0.186, 0.084):

1. **Everything is ~2x tighter at 300 mm**: PnP 2.7x in rotation and 3.3x in z (43 px tags instead of 27, 16 corners over 95 px), plane 1.9x / 2.3x (range), fused 2.0x / 2.7x. PnP and plane are equal (0.112 vs 0.129 deg, 0.042 vs 0.047 mm) and the fused pose is the best of the three, the same picture as the 40 mm grid flat at 300 mm (0.088 / 0.083 / 0.069) one size down.
2. **Tilt readings**: PnP 1.08 ± 0.12 deg, plane 0.34 ± 0.10 deg, the same 0.7 deg gap this board showed at 467 mm and the same direction as the 40 mm grid (PnP 0.98 vs plane 0.41). The plane's lean direction scatters over 22 deg because at 0.34 deg the direction is barely defined.
3. **The fusion is close to right here** (share 0.49 for two equal inputs, +17 % / +26 %), the one 300 mm case where the covariance model's PnP prediction (0.197 deg, measured 0.112) and the stale plane constant roughly cancel.

### 30 mm grid tilted ~5 deg at ~287 mm

Leaned 4.9 deg, 287 mm, 4/4 tags in all 200 frames, no saturated pixels.

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | 0.005 0.005 0.072 | 0.119 / 0.288 | 4.87 / 0.091 | 1.42 | 286.98 |
| B FFS plane | **0.005 0.008 0.034** | 0.095 / 0.201 | 5.22 / 0.091 | 0.77 | 286.98 |
| C ASIC depth plane | 0.030 0.041 0.344 | 1.14 / 2.30 | 6.5 / 1.06 | 7.4 | 287.0 |
| D fused (plane share 0.62 / z 0.56) | 0.004 0.006 0.036 | **0.073 / 0.158** | **5.08 / 0.065** | 0.65 | 286.98 |
| D fused, tilt-only model (share 0.62) | 0.004 0.006 0.033 | 0.073 / 0.158 | 5.09 / 0.065 | 0.64 | 286.98 |

Plane RMS 0.123 mm on 10 900 points, 100 % inliers, implied edge 30.19 mm. Fused (cov) -2 % rotation / -88 % z against the plane; tilt-only model +23 % / +3 %.

### 30 mm grid tilted ~11 deg at ~266 mm

Leaned 11.0 deg, 266 mm, 4/4 tags in all 200 frames, no saturated pixels.

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | 0.007 0.005 0.057 | 0.065 / 0.147 | 11.03 / 0.066 | 0.26 | 265.96 |
| B FFS plane | 0.006 0.005 0.032 | 0.084 / 0.176 | 11.70 / 0.076 | 0.32 | 265.13 |
| C ASIC depth plane | 0.038 0.034 0.381 | 0.95 / 2.10 | 11.3 / 0.84 | 4.4 | 265.6 |
| D fused (plane share 0.34 / z 0.56) | **0.006 0.004 0.032** | **0.053 / 0.114** | **11.25 / 0.051** | 0.20 | 265.49 |
| D fused, tilt-only model (share 0.24) | 0.006 0.004 0.043 | 0.054 / 0.116 | 11.19 / 0.053 | 0.21 | 265.76 |

Plane RMS 0.113 mm on 12 500 points, 100 % inliers, implied edge 30.12 mm. Fused (cov) gain: +9 % rotation, +9 % p95, -63 % z against the plane; tilt-only model +17 % / +21 % / -34 %.

### 30 mm grid tilted ~16 deg at ~251 mm

Leaned 16.2 deg, 251 mm, 4/4 tags in all 200 frames, 4 saturated pixels away from the tags.

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | 0.006 0.006 0.046 | 0.054 / 0.117 | 16.24 / 0.044 | 0.18 | 250.88 |
| B FFS plane | 0.006 0.007 0.027 | 0.080 / 0.154 | 17.01 / 0.066 | 0.22 | 249.91 |
| C ASIC depth plane | 0.039 0.035 0.384 | 0.92 / 2.15 | 16.4 / 0.83 | 2.9 | 249.8 |
| D fused (plane share 0.21 / z 0.57) | **0.005 0.006 0.026** | **0.048 / 0.093** | **16.40 / 0.039** | 0.15 | 250.33 |
| D fused, tilt-only model (share 0.12) | 0.005 0.006 0.040 | 0.052 / 0.097 | 16.33 / 0.040 | 0.16 | 250.76 |

Plane RMS 0.093 mm on 13 700 points, 100 % inliers, implied edge 30.11 mm. Fused (cov) gain: +2 % rotation, +6 % p95, -59 % z against the plane.

### 30 mm grid tilted ~20 deg at ~241 mm

Leaned 20.0 deg, 241 mm, 4/4 tags in all 200 frames, no saturated pixels.

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | 0.003 0.003 0.032 | 0.030 / 0.100 | 19.97 / 0.022 | 0.12 | 241.19 |
| B FFS plane | 0.005 0.005 0.027 | 0.068 / 0.150 | 20.68 / 0.057 | 0.16 | 240.18 |
| C ASIC depth plane | 0.036 0.031 0.350 | 0.82 / 1.81 | 20.5 / 0.71 | 2.0 | 239.9 |
| D fused (plane share 0.16 / z 0.57) | **0.004 0.004 0.021** | **0.028 / 0.084** | **20.08 / 0.021** | 0.10 | 240.62 |
| D fused, tilt-only model (share 0.08) | 0.004 0.004 0.029 | 0.029 / 0.088 | 20.03 / 0.020 | 0.11 | 241.10 |

Plane RMS 0.093 mm on 14 400 points, 100 % inliers, implied edge 30.13 mm. Fused (cov) gain: 0 % rotation, +5 % p95, -11 % z against the plane.

### 30 mm grid tilted ~24 deg at ~229 mm

Leaned 24.3 deg, 229 mm, 4/4 tags in all 200 frames, no saturated pixels.

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | 0.007 0.005 0.060 | 0.052 / 0.096 | 24.34 / 0.035 | 0.11 | 229.48 |
| B FFS plane | **0.007 0.006 0.024** | 0.065 / 0.132 | 24.84 / 0.053 | 0.11 | 228.56 |
| C ASIC depth plane | 0.033 0.037 0.291 | 0.84 / 1.80 | 24.4 / 0.72 | 1.5 | 228.0 |
| D fused (plane share 0.12 / z 0.56) | 0.007 0.005 0.029 | **0.047 / 0.092** | **24.40 / 0.032** | 0.10 | 228.96 |

Plane RMS 0.103 mm on 15 200 points, 100 % inliers, implied edge 30.06 mm. Fused (cov) gain: 0 % rotation, +1 % p95, -138 % z against the plane.

**30 mm grid at ~300 mm, the series so far** (rotation jitter median deg, z std mm, fused gain vs the better input)

| tilt (deg), range (mm) | rot PnP / plane / fused (deg) | rot gain (%) | z PnP / plane / fused (mm) | z gain (%) | plane share (0-1) |
| --- | --- | --- | --- | --- | --- |
| flat (1 deg), 303 mm | 0.112 / 0.129 / **0.109** | +2 % | 0.042 / 0.047 / **0.033** | **+21 %** | 0.80 |
| 5 deg, 287 mm | 0.119 / 0.095 / **0.073** | **+23 %** | 0.072 / **0.034** / 0.036 | -4 % | 0.62 |
| 11 deg, 266 mm | 0.065 / 0.084 / **0.053** | **+19 %** | 0.057 / **0.032** / **0.032** | +3 % | 0.34 |
| 16 deg, 251 mm | 0.054 / 0.080 / **0.048** | **+12 %** | 0.046 / 0.027 / **0.026** | +4 % | 0.21 |
| 20 deg, 241 mm | 0.030 / 0.068 / **0.028** | +6 % | 0.032 / 0.027 / **0.021** | **+23 %** | 0.16 |
| 24 deg, 229 mm | 0.052 / 0.065 / **0.047** | +8 % | 0.060 / **0.024** / 0.029 | -19 % | 0.12 |
1. **At 5 deg the plane is ahead** (0.095 vs 0.119 deg, 0.034 vs 0.072 mm z): the 43 px tags' PnP has not yet left its near-flat regime (0.119, flat 0.112), while the plane is where it always is for this ROI (0.10-0.13 deg, 0.03-0.05 mm). Same as the 80 mm tag at 7 deg at this range, one size down. z: PnP and plane agree to 0.00 mm (286.98 both), implied edge 30.19 mm against the 30.15 mm sidecar.
2. **The fusion under-weights the plane again** (share 0.23 where ~0.6 is right): fused rotation ties the plane and fused z is 2x worse than the plane. The tilt-only model (share 0.62) gets +23 % rotation and matches the plane in z, so the gain is there to be had with range-scaled constants.
3. **At 11 deg the PnP has taken the lead in rotation** (0.065 vs 0.084 deg, 1.3x) while the plane keeps z (0.032 vs 0.057 mm, 1.8x): the crossover for this board at ~270 mm sits around 8 deg (it was ~6-9 deg at 437-467 mm). Tilt readings 0.7 deg apart (plane more, as on this board at 467 mm), z 0.8 mm apart. The fused pose gains 9 % in rotation but, with the z share at 0.09, loses 63 % in z against the plane; the tilt-only model (share 0.24) gets +17 % / -34 %. A z-only plane preference past the rotation crossover is what this board wants at every tilt measured.
4. **16 deg confirms the pattern**: PnP 1.5x ahead in rotation (0.054 vs 0.080), plane 1.7x ahead in z (0.027 vs 0.046 mm), fused = PnP (+2 %) and -59 % in z. Tilt readings 0.8 deg apart (plane more), z 1.0 mm apart.
5. **20 deg**: PnP 0.030 deg, 2.3x ahead of the plane (0.068) and now nearly level with it in z (0.032 vs 0.027 mm); fused = PnP, -11 % z. The 30 mm grid at ~250-300 mm in one line: plane ahead below ~8 deg in rotation and in z up to ~16 deg; PnP ahead in rotation from ~8 deg on, 2x by 20 deg. Tilt readings 0.7 deg apart (plane more) at every tilt of this board from 11 deg up, z 1.0 mm apart.
6. **24 deg**: PnP 0.052 deg, 1.3x ahead of the plane's 0.065 (the 20 deg capture's 0.030 was the low end of the run-to-run corner-noise band), but the PnP z has opened up again to 0.060 mm against the plane's 0.024 (2.5x): the 43 px tags' foreshortened edges cost the PnP depth at 24 deg, as the 27 px tags did at 467 mm. Fused = PnP, so -138 % in z. Over the whole series the plane z is the better one at every tilt of this board except 20 deg, by 1.3-2.5x.

## 30 mm grid flat at ~223 mm (2026-11-11): tags at 58 px, third range for this board

Same grid, flat (PnP tilt 0.8 deg), 223 mm, tags 58 px, slightly left of centre. 4/4 tags in all 200 frames; a highlight elsewhere in the frame did not touch the tags.

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | 0.005 0.002 0.021 | **0.043 / 0.187** | 0.79 / 0.045 | 4.6 | 223.19 |
| B FFS plane | 0.004 0.003 0.018 | 0.055 / 0.111 | 0.78 / 0.047 | 3.4 | 222.67 |
| C ASIC depth plane | 0.035 0.033 0.289 | 0.80 / 1.53 | 1.0 / 0.47 | 63 | 224.0 |
| D fused (plane share 0.73 / z 0.62) | **0.004 0.002 0.014** | **0.043 / 0.094** | **0.78 / 0.037** | 2.8 | 222.87 |
| D fused, tilt-only model (share 0.69) | 0.004 0.002 0.014 | 0.042 / 0.091 | 0.78 / 0.036 | 2.8 | 222.83 |

Plane RMS 0.089 mm on 17 900 points, 100 % inliers, implied edge 30.15 mm (= sidecar). Fused (cov) gain: +21 % rotation median, +40 % p95, -11 % z against the plane; tilt-only model +2 % / +18 % / +22 %.

**30 mm grid, flat, three ranges** (rotation jitter median deg, z std mm)

| range (mm) | tag side (px) | PnP rot (deg) / z (mm) | plane rot (deg) / z (mm) | fused rot (deg) / z (mm) | fused gain rot / z (%) | PnP tilt / plane tilt (deg) |
| --- | --- | --- | --- | --- | --- | --- |
| 467 mm | 27 | 0.304 / 0.138 | 0.247 / 0.109 | **0.203** / **0.079** | **+18 %** / **+28 %** | 2.95 / 1.03 |
| 303 mm | 43 | 0.112 / 0.042 | 0.129 / 0.047 | **0.109** / **0.033** | +2 % / **+21 %** | 1.08 / 0.34 |
| 223 mm | 58 | **0.043** / 0.021 | 0.055 / 0.018 | **0.043** / **0.014** | +1 % / **+20 %** | 0.79 / 0.78 |
1. **Range sweep, flat grid**: the PnP tightens 7x in rotation and 6.5x in z from 467 to 223 mm (tag 27 → 58 px, roughly 1/px²·⁵), the plane 4.5x / 6x (roughly z²), the fused pose 5.5x / 4x. PnP and plane stay within 20 % of each other at all three ranges and the fused pose beats both in rotation by 17-25 % at each.
2. **The PnP tilt bias on this board vanishes at 223 mm**: PnP 0.79 vs plane 0.78 deg, after 2.0 deg apart at 467 mm and 0.7 deg at 303 mm. The near-flat IPPE tilt error of a small grid shrinks with the tags' pixel size; at 58 px a fronto-parallel 2x2 grid reads its tilt right to 0.1 deg.
3. **z**: PnP 0.021 and plane 0.018 mm, the tightest z of the whole series; mean z agrees to 0.5 mm and the implied edge sits exactly on the sidecar value (30.15 mm).
4. The fused z share (0.07) is now too low rather than too high: the model's near-flat z floor keeps the PnP z prediction at 0.037 mm (measured 0.021) and its plane constant at 0.14 mm (measured 0.018), so it mixes 93 % PnP into a z where the plane is slightly better; -11 %. Same range-scaling fix as everywhere else.

## 80 mm tag flat at ~220 mm (2026-11-11): tag at 155 px, third range for the single tag

The 80.1 mm tag centred, flat (PnP tilt 1.1 deg), 220 mm, 155 px, 200 frames, no saturated pixels near the tag.

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | **0.007 0.010 0.017** | 0.045 / 0.106 | 1.14 / 0.051 | 2.1 | 220.46 |
| B FFS plane | 0.005 0.009 0.026 | 0.048 / 0.109 | 1.06 / 0.046 | 2.1 | 221.05 |
| C ASIC depth plane | 0.15 0.17 0.57 | 1.52 / 2.91 | 2.1 / 1.0 | 57 | 221.4 |
| D fused (plane share 0.66 / z 0.69) | 0.005 0.008 0.018 | **0.037 / 0.079** | **1.08 / 0.034** | 1.6 | 220.87 |
| D fused, tilt-only model (share 0.69) | 0.005 0.008 0.019 | 0.039 / 0.082 | 1.08 / 0.035 | 1.6 | 220.87 |

Plane RMS 0.096 mm on 24 300 points, 100 % inliers, implied edge 80.31 mm (+0.26 %). Fused (cov) gain: +27 % rotation median, +25 % p95, +6 % z.

**Single 80 mm tag, flat, three ranges** (rotation jitter median deg, z std mm)

| range (mm) | tag side (px) | PnP rot (deg) / z (mm) | plane rot (deg) / z (mm) | fused rot (deg) / z (mm) | fused gain rot / z (%) | PnP tilt dir std (deg) | PnP tilt / plane tilt (deg) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 465 mm (runs 1-2) | 74 | 0.26-0.35 / 0.28-0.35 | 0.17-0.19 / 0.14 | **0.15-0.16 / 0.12** | **+9-15 % / +15 %** | 29-37 deg | 1.0-1.1 / 1.0 |
| 301 mm | 114 | 0.250 / **0.029** | 0.102 / 0.059 | **0.097** / 0.043 | +5 % / -46 % | 12 deg | 0.83 / 0.33 |
| 220 mm | 155 | 0.045 / **0.017** | 0.048 / 0.026 | **0.037** / 0.018 | **+16 %** / -5 % | 2.1 deg | 1.14 / 1.06 |
1. **At 155 px the lone fronto-parallel tag's PnP normal becomes observable**: 0.045 deg rotation jitter, 5.5x better than at 114 px (0.250) after only 1.4x from 74 to 114 px, and the lean direction holds to 2 deg (12 deg at 114 px, 30-37 deg at 74 px). The near-flat IPPE ambiguity that kept the PnP at 0.25-0.35 deg at 465 and 301 mm lets go somewhere between 114 and 155 px at this corner noise (~0.04 px). PnP and plane now tie in rotation (0.045 vs 0.048), the PnP wins z (0.017 vs 0.026, lever arm) and the fused pose is the best in both (+27 % / +6 %).
2. **Tilt readings agree** (PnP 1.14, plane 1.06 deg), as on the 30 mm grid at 223 mm; at 301 and 465 mm the PnP read this sheet anywhere from 0.5 to 2.9 deg.
3. **Plane**: 0.048 deg / 0.026 mm, 2x better than at 301 mm (24 300 points, z² for depth), the best plane normal of the series.
4. z mean 0.6 mm apart (plane farther), implied edge +0.26 % as at 301 mm (+0.27 %): the single-tag corner bias is a constant fraction of the edge, not of the range.

## 40 mm grid flat at ~223 mm (2026-11-11): tags at 77 px, third range for this grid

The 2x2 grid of 40.25 mm tags centred, flat (PnP tilt 0.9 deg), 223 mm, tags 77 px, one target with its pose at the grid centre. 4/4 tags in all 200 frames; a highlight elsewhere in the frame did not touch the tags. The 80 mm tag sits at the left edge, not evaluated.

| method | pos std x y z (mm) | rot dev med / p95 (deg) | tilt mean / std (deg) | tilt dir std (deg) | z mean (mm) |
| --- | --- | --- | --- | --- | --- |
| A apriltag3 PnP | 0.002 0.004 0.037 | 0.042 / 0.110 | **0.94 / 0.015** | 3.2 | 222.96 |
| B FFS plane | **0.004 0.006 0.021** | 0.036 / 0.080 | 1.05 / 0.031 | 1.8 | 222.06 |
| C ASIC depth plane | 0.047 0.054 0.315 | 0.72 / 1.38 | 1.4 / 0.52 | 38 | 222.8 |
| D fused (plane share 0.45 / z 0.47) | 0.003 0.005 0.023 | **0.030 / 0.064** | 0.99 / 0.015 | 1.9 | 222.54 |
| D fused, tilt-only model (share 0.69) | 0.003 0.005 0.019 | 0.030 / 0.059 | 1.02 / 0.021 | 1.6 | 222.34 |

Plane RMS 0.123 mm on 30 600 points, 100 % inliers, implied edge 40.20 mm (calipers 40.25). Fused (cov) gain: +19 % rotation median, +10 % p95, -71 % z against the plane; tilt-only model +17 % / +26 % / +10 %.

**2x2 grid of 40 mm tags, flat and centred, three ranges** (rotation jitter median deg, z std mm)

| range (mm) | tag side (px) | PnP rot (deg) / z (mm) | plane rot (deg) / z (mm) | fused rot (deg) / z (mm) | fused gain rot / z (%) | PnP tilt / plane tilt (deg) |
| --- | --- | --- | --- | --- | --- | --- |
| 465 mm (runs 1-3) | 37 | 0.19-0.22 / 0.09-0.12 | 0.17-0.18 / 0.09-0.12 | **0.127-0.146 / 0.064-0.084** | **+21-30 % / +20-29 %** | 1.25-1.97 / 0.67-1.00 |
| 303 mm | 57 | 0.088 / 0.050 | 0.083 / 0.046 | **0.064** / **0.033** | **+23 %** / **+27 %** | 0.98 / 0.41 |
| 223 mm | 77 | 0.042 / 0.037 | 0.036 / **0.021** | **0.030** / 0.023 | **+18 %** / -10 % | 0.94 / 1.05 |
1. **Flat grid, range sweep**: PnP 5x tighter in rotation and 3x in z from 465 to 223 mm, plane 5x / 5x, fused 5x / 2x. PnP and plane tie in rotation at every range (the grid's 16 corners constrain the normal as well as ~30 000 depth points do) and the fused pose beats both in rotation by 16-25 % at every range. In z the plane pulls ahead as the range drops (1.8x at 223 mm) while the fused z follows the PnP (z share 0.03): the model's near-flat z floor is meant for a lone square, not a grid, and its plane constant is a 465 mm value.
2. **Tilt readings agree** (0.94 vs 1.05 deg), as for the other two targets at ~220 mm; at 303 mm this grid still read 0.6 deg apart and at 465 mm 0.6-1.0 deg. Across all three targets, the near-flat PnP tilt bias of a small target disappears once its tags reach ~60-80 px.
3. **Tightest rotation of the whole series**: fused 0.029 deg (p95 0.072) on this grid at 223 mm; plane 0.036 deg.

## Cycle time (RTX 3080 Laptop, [live.py](http://live.py), 60 frames)

| stage | median (ms) |
| --- | --- |
| AprilTag3 detect (848x480, decimate 2) | 1.9 |
| PnP | 0.2 |
| Fast-FoundationStereo (preprocess 1.7 + TensorRT fp16 ~89 + crop/mask 1) | **92.4** |
| back-projection + RANSAC(100) + SVD + pose | 4.3 |
| **end to end** | **99.4 (10 Hz) vs 2.1 for PnP alone** |

The GPU inference is 93 % of the cycle and fixed by the engine size (whole 864x480 frame), so cropping the tag does not help; a smaller export (e.g. 480x288 around the tag, or the lighter 20_30_48 checkpoint) would be the next step if 10 Hz matters. Running AprilTag3 in parallel with the GPU inference saves only the 2 ms of detect + PnP (the plane step needs both); frame pipelining raises throughput to ~10.8 Hz without changing latency.

# Range-aware fusion model (2026-11-11): every run re-fused from the cached disparities

The 465 mm constants in `fuse.py` (plane 0.2° / 0.14 mm, near-flat floors keyed to 74 / 37 px tags) were why the fused pose lost against its better input at 300 and 220 mm (above: -47 % on the flat 80 mm tag, -85 % on the grid z, -135 % on the 30 mm grid at 24 deg). With three ranges per board the constants were replaced by laws fitted on all 42 run × board cells (`results/model_dataset.csv`):

- **Plane normal sigma** = 0.226° × (z / 465 mm)^0.80 × (N / 5600)^-0.56, N = inlier points on the plane (measured / predicted: median 0.96, p5 0.80, p95 1.28).
- **Plane z sigma** = 0.128 mm × (z / 465 mm)^2.18 (median 0.95, p5 0.75, p95 1.41). Both are evaluated per frame from the plane's own z and point count, so a 300 mm plane is trusted 2x more and a 220 mm plane 4-5x more than before.
- **PnP sigma**: unchanged first-order covariance with the tilt- and size-dependent corner noise, but the near-flat floor is now keyed to the target's image *extent* (largest corner spread): 0.2° up to 110 px, fading to zero at 150 px (the 155 px lone tag and the 145 px grids showed no excess), with its reach growing from 3° (small targets) to 9° (the 114-124 px lone tag, whose near-flat regime lasted to ~12° at 275 mm). The z floor is kept for lone tags below 110 px only; grids get none.
- A first pass used a constant 0.035 px corner noise instead of the tilt term: it removed the range losses but over-trusted the plane on tilted single tags at 465 mm (22 / 24 deg: -21 / -16 % against ±3 % before), because the measured corner noise really does fall from 0.040 px flat to 0.023 px past 20 deg. The tilt term stays.

`compare.py` now writes three fused variants per run: `fused_pnp_ffs` (range model, the D row from here on), `fused_cov465` (the previous constants) and `fused_tiltmodel` (the first tilt-only model). The per-run D rows, the tilt-series tables and the range tables above have been updated to the range model (the `D fused, tilt-only model` rows and the prose notes about mis-weighting at 300 / 220 mm describe the 465 model as it stood when those runs were taken); `results/summary.md` carries all three variants. Gain = 1 - fused / better input, over all 42 cells:

| model | rotation gain: mean (%) | worst (%) | cells below -5 % | cells at or above +10 % | z gain: mean (%) | worst (%) | cells below -5 % | cells at or above +10 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 465 mm constants | +6 % | -79 % | 4 / 42 | 15 | -10 % | -138 % | 15 / 42 | 14 |
| **range model** | **+10 %** | -24 % | **2 / 42** | 16 | **+7 %** | -73 % | 11 / 42 | **26** |

Per cell (green bold = fused gain ≥ 10 % against the better input, red = loss ≤ -5 %):

| board | run | rot PnP / plane (deg) | rot fused (deg), 465 model (gain %) | rot fused (deg), range model (gain %) | z PnP / plane (mm) | z fused (mm), 465 model (gain %) | z fused (mm), range model (gain %) | plane share 465 → range (0-1) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tag 80 mm (74 px) | flat 1 | 0.345 / 0.171 | **0.149 (+13 %)** | 0.154 (+9 %) | 0.354 / 0.138 | **0.118 (+15 %)** | **0.117 (+15 %)** | 0.70 → 0.67 |
| tag 80 mm (74 px) | flat 2 | 0.255 / 0.189 | **0.160 (+15 %)** | **0.161 (+15 %)** | 0.283 / 0.146 | **0.124 (+15 %)** | **0.124 (+15 %)** | 0.70 → 0.67 |
| tag 80 mm (74 px) | flat 3 | 0.178 / 0.180 | **0.138 (+23 %)** | **0.141 (+21 %)** | 0.070 / 0.144 | 0.116 (-66 %) | 0.121 (-73 %) | 0.60 → 0.54 |
| tag 80 mm (74 px) | 5 deg | 0.199 / 0.229 | **0.142 (+29 %)** | **0.147 (+26 %)** | 0.127 / 0.150 | **0.096 (+24 %)** | **0.103 (+19 %)** | 0.42 → 0.37 |
| tag 80 mm (74 px) | 12 deg | 0.116 / 0.227 | **0.104 (+10 %)** | **0.105 (+10 %)** | 0.157 / 0.138 | **0.105 (+24 %)** | **0.102 (+26 %)** | 0.16 → 0.15 |
| tag 80 mm (74 px) | 22 deg | 0.053 / 0.242 | 0.054 (-3 %) | 0.054 (-3 %) | 0.121 / 0.140 | **0.094 (+22 %)** | **0.095 (+21 %)** | 0.07 → 0.07 |
| tag 80 mm (74 px) | 24 deg | 0.050 / 0.228 | 0.049 (+3 %) | 0.049 (+2 %) | 0.076 / 0.140 | 0.070 (+8 %) | 0.081 (-7 %) | 0.06 → 0.07 |
| tag 80 mm (74 px) | 300 mm flat | 0.250 / 0.102 | 0.150 (-47 %) | 0.097 (+5 %) | 0.029 / 0.059 | 0.039 (-33 %) | 0.043 (-46 %) | 0.52 → 0.84 |
| tag 80 mm (74 px) | 300 mm tag 24 deg | 0.054 / 0.110 | 0.052 (+3 %) | 0.051 (+5 %) | 0.034 / 0.045 | 0.033 (+5 %) | **0.030 (+14 %)** | 0.03 → 0.21 |
| tag 80 mm (74 px) | 300 mm tag 20 deg | 0.065 / 0.126 | 0.061 (+7 %) | **0.056 (+14 %)** | 0.031 / 0.056 | 0.029 (+5 %) | 0.034 (-10 %) | 0.05 → 0.25 |
| tag 80 mm (74 px) | 300 mm tag 12.5 deg | 0.107 / 0.106 | 0.098 (+7 %) | **0.079 (+25 %)** | 0.059 / 0.048 | 0.054 (-12 %) | **0.038 (+21 %)** | 0.08 → 0.34 |
| tag 80 mm (74 px) | 300 mm tag 7 deg | 0.255 / 0.116 | 0.208 (-80 %) | 0.106 (+8 %) | 0.094 / 0.057 | 0.085 (-48 %) | 0.053 (+8 %) | 0.18 → 0.64 |
| tag 80 mm (74 px) | 220 mm tag flat | 0.045 / 0.048 | **0.033 (+25 %)** | **0.037 (+16 %)** | 0.017 / 0.026 | 0.016 (+9 %) | 0.018 (-5 %) | 0.38 → 0.66 |
| grid 40 mm (37 px) | flat 1 | 0.193 / 0.173 | **0.136 (+21 %)** | **0.131 (+24 %)** | 0.105 / 0.120 | **0.083 (+21 %)** | **0.084 (+20 %)** | 0.42 → 0.50 |
| grid 40 mm (37 px) | flat 2 | 0.195 / 0.182 | **0.136 (+25 %)** | **0.127 (+30 %)** | 0.117 / 0.111 | **0.083 (+25 %)** | **0.083 (+25 %)** | 0.42 → 0.50 |
| grid 40 mm (37 px) | flat 3 | 0.217 / 0.184 | **0.148 (+20 %)** | **0.146 (+21 %)** | 0.090 / 0.091 | **0.065 (+28 %)** | **0.064 (+29 %)** | 0.42 → 0.47 |
| grid 40 mm (37 px) | 5 deg | 0.070 / 0.188 | 0.074 (-6 %) | 0.074 (-6 %) | 0.082 / 0.119 | **0.064 (+22 %)** | **0.067 (+19 %)** | 0.23 → 0.23 |
| grid 40 mm (37 px) | 12 deg | 0.092 / 0.198 | 0.084 (+9 %) | **0.083 (+10 %)** | 0.191 / 0.099 | 0.127 (-29 %) | 0.112 (-14 %) | 0.10 → 0.12 |
| grid 40 mm (37 px) | 22 deg | 0.054 / 0.197 | 0.051 (+6 %) | 0.051 (+5 %) | 0.063 / 0.097 | **0.052 (+18 %)** | **0.055 (+13 %)** | 0.05 → 0.07 |
| grid 40 mm (37 px) | 24 deg | 0.026 / 0.177 | 0.025 (+5 %) | 0.026 (+3 %) | 0.060 / 0.104 | 0.055 (+8 %) | 0.060 (-1 %) | 0.04 → 0.06 |
| grid 40 mm (37 px) | 300 mm flat | 0.049 / 0.087 | 0.050 (-2 %) | 0.061 (-24 %) | 0.073 / 0.033 | 0.062 (-85 %) | 0.036 (-8 %) | 0.44 → 0.65 |
| grid 40 mm (37 px) | 300 mm g40 centred | 0.088 / 0.083 | **0.069 (+17 %)** | **0.064 (+23 %)** | 0.050 / 0.046 | 0.044 (+3 %) | **0.033 (+27 %)** | 0.41 → 0.68 |
| grid 40 mm (37 px) | 300 mm g40 7.5 deg | 0.036 / 0.077 | 0.033 (+7 %) | 0.035 (+2 %) | 0.021 / 0.033 | 0.020 (+6 %) | **0.018 (+16 %)** | 0.06 → 0.34 |
| grid 40 mm (37 px) | 300 mm g40 12.5 deg | 0.041 / 0.071 | 0.041 (+1 %) | **0.037 (+11 %)** | 0.019 / 0.030 | 0.018 (+5 %) | **0.016 (+14 %)** | 0.03 → 0.18 |
| grid 40 mm (37 px) | 300 mm g40 21 deg | 0.042 / 0.063 | 0.042 (+0 %) | 0.040 (+5 %) | 0.021 / 0.029 | 0.020 (+3 %) | **0.017 (+18 %)** | 0.01 → 0.11 |
| grid 40 mm (37 px) | 300 mm g40 23 deg | 0.020 / 0.059 | 0.020 (-1 %) | 0.019 (+4 %) | 0.016 / 0.029 | 0.015 (+2 %) | 0.015 (+5 %) | 0.01 → 0.10 |
| grid 40 mm (37 px) | 220 mm g40 flat | 0.042 / 0.036 | **0.029 (+19 %)** | **0.030 (+18 %)** | 0.037 / 0.021 | 0.036 (-75 %) | 0.023 (-10 %) | 0.37 → 0.45 |
| grid 30 mm (27 px) | g30 flat | 0.304 / 0.247 | **0.186 (+25 %)** | **0.203 (+18 %)** | 0.138 / 0.109 | **0.084 (+23 %)** | **0.079 (+28 %)** | 0.67 → 0.53 |
| grid 30 mm (27 px) | g30 4 deg | 0.390 / 0.295 | **0.201 (+32 %)** | **0.194 (+34 %)** | 0.183 / 0.109 | **0.097 (+12 %)** | **0.095 (+13 %)** | 0.59 → 0.49 |
| grid 30 mm (27 px) | g30 9.5 deg | 0.090 / 0.258 | 0.095 (-5 %) | 0.093 (-3 %) | 0.132 / 0.088 | 0.081 (+9 %) | **0.076 (+14 %)** | 0.23 → 0.17 |
| grid 30 mm (27 px) | g30 17 deg | 0.126 / 0.238 | 0.117 (+7 %) | 0.118 (+6 %) | 0.278 / 0.098 | 0.159 (-62 %) | 0.124 (-26 %) | 0.11 → 0.09 |
| grid 30 mm (27 px) | g30 20 deg | 0.065 / 0.224 | 0.068 (-5 %) | 0.068 (-5 %) | 0.136 / 0.094 | 0.090 (+4 %) | **0.081 (+14 %)** | 0.09 → 0.07 |
| grid 30 mm (27 px) | g30 24 deg | 0.065 / 0.243 | 0.062 (+5 %) | 0.062 (+4 %) | 0.181 / 0.103 | 0.113 (-10 %) | **0.092 (+10 %)** | 0.07 → 0.06 |
| grid 30 mm (27 px) | g30 17 deg 3/4 tags | 0.087 / 0.253 | 0.084 (+3 %) | 0.082 (+5 %) | 0.097 / 0.097 | **0.067 (+30 %)** | **0.071 (+26 %)** | 0.17 → 0.11 |
| grid 30 mm (27 px) | g30 24 deg 3/4 tags | 0.071 / 0.198 | 0.065 (+8 %) | 0.067 (+6 %) | 0.196 / 0.091 | 0.094 (-4 %) | **0.080 (+12 %)** | 0.10 → 0.07 |
| grid 30 mm (27 px) | 300 mm g30 flat | 0.112 / 0.129 | **0.093 (+17 %)** | 0.109 (+2 %) | 0.042 / 0.047 | **0.031 (+25 %)** | **0.033 (+21 %)** | 0.49 → 0.80 |
| grid 30 mm (27 px) | 300 mm g30 5 deg | 0.119 / 0.095 | 0.097 (-2 %) | **0.073 (+23 %)** | 0.072 / 0.034 | 0.064 (-85 %) | 0.036 (-4 %) | 0.23 → 0.62 |
| grid 30 mm (27 px) | 300 mm g30 11 deg | 0.065 / 0.084 | 0.059 (+9 %) | **0.053 (+19 %)** | 0.057 / 0.032 | 0.052 (-61 %) | 0.032 (+3 %) | 0.09 → 0.34 |
| grid 30 mm (27 px) | 300 mm g30 16 deg | 0.054 / 0.080 | 0.053 (+3 %) | **0.048 (+12 %)** | 0.046 / 0.027 | 0.043 (-60 %) | 0.026 (+4 %) | 0.04 → 0.21 |
| grid 30 mm (27 px) | 300 mm g30 20 deg | 0.030 / 0.068 | 0.030 (+0 %) | 0.028 (+6 %) | 0.032 / 0.027 | 0.030 (-12 %) | **0.021 (+23 %)** | 0.03 → 0.16 |
| grid 30 mm (27 px) | 300 mm g30 24 deg | 0.052 / 0.065 | 0.052 (+0 %) | 0.047 (+8 %) | 0.060 / 0.024 | 0.057 (-135 %) | 0.029 (-19 %) | 0.02 → 0.12 |
| grid 30 mm (27 px) | 220 mm g30 flat | 0.043 / 0.055 | **0.034 (+21 %)** | 0.043 (+1 %) | 0.021 / 0.018 | 0.020 (-13 %) | **0.014 (+20 %)** | 0.42 → 0.73 |

What is left: the remaining losses are cells where one input's *measured* jitter is far from its model for that capture, not range effects. Flat 3 tag z (PnP z 0.070 mm against 0.28-0.35 in the two identical captures before it), 300 mm flat grid rotation (PnP 0.049 here, 0.088 in the centred repeat of the same geometry: the run-to-run corner-noise swing), 300 mm flat tag z (a 115 px lone tag's PnP z is 2x tighter than its first-order covariance says) and the 17 deg 30 mm grid z (PnP z 0.278, an outlier capture). A per-frame corner-noise estimate from the detector's own residuals would move the model with the capture; the static model cannot.

# Verdict

- **Single tag, fronto-parallel (< ~5-10 deg): yes, FFS + RANSAC improves the pose.** Plane alone: 2-3x tighter rotation with a usable normal direction, 2x tighter z, z matching the grid's caliper scale instead of carrying the ~0.5 % single-tag edge bias, and no IPPE two-fold flip. Fused: 0.14-0.16 deg at 465 mm (PnP 0.18-0.35, plane 0.17-0.19) and 0.12 mm z (PnP 0.28-0.35, plane 0.14); 0.097 deg at 300 mm (PnP 0.250, plane 0.102). Cost: ~100 ms per frame (10 Hz) and a GPU, against 2 ms.
- **Single tag tilted: 12 deg PnP ahead 2x, 24 deg PnP ahead 4-5x** (0.05 vs 0.23 deg, 0.08 vs 0.14 mm) at 465 mm; the fused pose follows the PnP there (0.105 deg at 12 deg, +10 %; 0.049 at 24 deg, +2 %). At 300 mm the near-flat regime lasts to ~12 deg and the fused pose is the one to use: 0.106 deg at 7 deg (PnP 0.255, plane 0.116), 0.079 at 12.5 deg (+25 % over either input), 0.056 at 20 deg (+14 %), 0.051 at 24 deg (+5 %). Only the z-bias advantage of the plane remains past ~15 deg.
- **Grid, or any target spanning the image: no rotation gain from the plane alone** at any tilt, but the fusion still pays flat and near-flat: 40 mm grid flat at 465 mm fused 0.127-0.146 deg (+21-30 % over the better input), 30 mm grid flat / 4 deg +18 / +34 %, 30 mm grid at 300 mm +12-23 % from 5 to 16 deg, 40 mm grid at 300 mm +23 % flat and +11 % at 12.5 deg; past ~20 deg fused = PnP within 5 %. Grid z: the fused z sits at the plane's level (0.021-0.036 mm at 220-300 mm, 0.064-0.084 mm at 465 mm), 1.5-2x better than the grid PnP z.
- **Fused (D) is the version to ship if the GPU time is spent anyway**: covariance-based PnP weights and a range- and point-count-scaled plane sigma give the best of both at every range and tilt measured: over the 42 run × board cells (220-465 mm, 27-155 px tags, 0-24 deg) rotation +10 % mean against the better input, 40 of 42 cells within 5 % of it or better; z +7 % mean, 26 cells at or above +10 %. Headline fused numbers: 0.15 deg flat single tag and 0.13 deg flat grid at 465 mm, 0.10 deg flat single tag and 0.06 deg flat grid at 300 mm, 0.04 / 0.03 deg at 220 mm, 0.02-0.05 deg at 20-24 deg tilt; z 0.12 mm (465), 0.03-0.04 mm (300), 0.014-0.023 mm (220). The FFS stage can be skipped when the PnP tilt is above ~10-15 deg at 465 mm (plane share < 15 %), but at 220-300 mm the plane keeps a 10-35 % share out to 24 deg. Take z from the plane rather than the weighted mean if the single-tag edge bias matters: the fusion weights are jitter weights, not bias weights. Known gap: the model's corner-noise constants are fixed, while the measured corner noise of 27 px tags varies ~2x between captures; a per-frame noise estimate would close it.
- Position x/y never changes (same 2D corners); the D405 ASIC depth cannot replace the learned stereo here.
- **Detection, not pose, is the first limit for small tags**: 27 px tags at quad_decimate 2 lost one tag of four to a nearby specular highlight in three runs (threshold-tile reach 24 px); decimate 1 or more IR gain fixes it.
- **The smaller the lone fronto-parallel square, the larger the plane's advantage**: 2-3x at 74 px, 3-6x at 57 px (p95 4-6x, with the PnP tilt bimodal on one of four 40 mm tags and its direction unobservable on another); the plane normal of a 57 px tag at 300 mm (0.13-0.16 deg) is as good as the 80 mm tag's at 465 mm.
- **Closer range (300 mm) helps the plane most**: 2x tighter normal and z, the best fronto-parallel single-tag normal of the series (0.10 deg), while the single-tag PnP z becomes very tight (0.03 mm); the range-aware plane sigma (z^0.8 for the normal, z^2.2 for depth) is what makes the fused pose usable away from ~465 mm.
- Not covered: smaller/farther tags, other lighting, other cameras (the fusion constants are D405-IR measurements at 220-465 mm). `live.py --save` + `compare.py` handle those; the plane settings need no retuning.

# Repo map

- `ffs_tag/realsense_stereo.py` D405 streaming + intrinsics; `ffs_tag/ffs.py` TensorRT engine wrapper; `ffs_tag/plane.py` RANSAC/SVD plane + pose from plane; `ffs_tag/hybrid.py` ROI + plane pose; `ffs_tag/fuse.py` fusion model.
- `capture.py` frames to disk, `compare.py` offline four-method comparison (caches FFS disparities), `live.py` single-process live loop with cycle time, `summarize_runs.py` → `results/summary.md`, `make_overview.py` → `results/tilt_overview.png`.
- `results/d405_*/results.md` per-run tables and `diag_*.png` plane diagnostics; `boards/` sidecars for the 30 mm grid.
- Dates: flat runs 2026-11-09, tilt series and 30 mm grid 2026-11-10.
