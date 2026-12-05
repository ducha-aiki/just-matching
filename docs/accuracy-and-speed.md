# Accuracy and speed

## LightGlue

Every backend is checked against the original LightGlue (PyTorch) on 6 pairs, with both checkpoints: 2048
ALIKED keypoints per image, or 2048 RaCo keypoints described by ALIKED.

- **FP32**: on all 12 runs and on every backend, the original's matches, with scores within 2e-4; with the
  adaptive options, the original's stop layer and the original's decision for every keypoint. LightGlue's
  tokens drift with depth in any float32 run, the original's included (by 4e-4 at layer 5, against a float64
  run of it), so the layers are checked against float64: every backend is within 4 times the original's own
  float32 error, and the CPU is closer than the original on average.
- **FP16** (Metal, CUDA, WebGPU): the same stop layers, at least 98 % of the matches the same, scores within 0.11.

Milliseconds per pair, 2048 keypoints per image, best of 8 runs; fixed depth (9 layers), then with the adaptive
defaults on three pairs (consecutive views, a large change of scale, different places), which stop after 7, 7
and 4 layers:

| | Metal FP32 | pairs/s | Metal FP16 | pairs/s | WebGPU FP32 | pairs/s | WebGPU FP16 | pairs/s | CPU | pairs/s | PyTorch MPS FP32 | pairs/s | PyTorch MPS FP16 | pairs/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fixed depth | 38 | 26 | 11 | 91 | 54 | 19 | 38 | 26 | 154 | 6.5 | 75 | 13 | 60 | 17 |
| Adaptive | 16 to 27 | 37 to 63 | 5 to 9 | 111 to 200 | 24 to 42 | 24 to 42 | 18 to 30 | 33 to 56 | 61 to 106 | 9.4 to 16 | 36 to 80 | 13 to 28 | 31 to 69 | 14 to 32 |

On an M5 Pro (macOS 26). On an RTX 2070 Max-Q laptop:

| | CUDA FP32 | pairs/s | CUDA FP16 | pairs/s | PyTorch CUDA FP32 | pairs/s | PyTorch CUDA FP16 | pairs/s |
|---|---|---|---|---|---|---|---|---|
| Fixed depth | 37 | 27 | 14 | 71 | 95 to 99 | 10 to 11 | 94 to 98 | 10 to 11 |
| Adaptive | 15 to 26 | 38 to 67 | 6 to 11 | 91 to 167 | 40 to 74 | 14 to 25 | 44 to 74 | 14 to 23 |

In Chrome on the M5 Pro, a pair of the demo's sample set takes 71 ms in FP32 and 49 ms in FP16 at fixed depth,
38 and 28 ms with the adaptive defaults (medians). As in the original, stopping early on images of different
places lets through more stray matches than running all layers (39 against 18 on the pair above); they are
outliers.

LighterGlue (`lightglue-xfeat`, 2048 XFeat keypoints per image, 6 pairs) gives the original's matches on the CPU,
Metal, WebGPU and CUDA in FP32, scores within 6e-4 (its one head of 96 channels has larger logits: the original's
own float32 scores drift by 2.6e-4 from float64); FP16 keeps 99 % of the matches. Milliseconds per pair, LaMAR
pair, adaptive defaults:

| CPU (M5 Pro) | pairs/s | Metal FP32 | pairs/s | Metal FP16 | pairs/s | WebGPU FP32 | pairs/s | WebGPU FP16 | pairs/s | CUDA FP32 | pairs/s | CUDA FP16 | pairs/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 38 | 26 | 11 | 91 | 4 | 250 | 17 | 59 | 13 | 77 | 9 | 111 | 5 | 200 |

CUDA on the RTX 2070 Max-Q, the rest on the M5 Pro (WebGPU natively, through Dawn). In Chrome on the M5 Pro a pair
of the demo's sample set takes 23 ms in FP32 and 19 ms in FP16.

## FlexGlue

### Agreement with the original

Every backend is checked against the original FlexGlue (release v0.1, PyTorch) on 6 pairs: FlexGlue's and
ALIKED's sample images, with 2048 RaCo keypoints per image, at 512 px with 9 layers and at 384 px with 5 layers.
In FP32:

| Backend | Matches | Predicted points | Confidences |
|---|---|---|---|
| CPU | identical on all 12 runs | within 4.8e-4 px | within 1.6e-5 |
| Metal | identical on all 12 runs | within 1.9e-4 px | within 5.6e-6 |
| CUDA | identical on all 12 runs | within 4.1e-4 px | within 1.5e-5 |
| WebGPU (native) | identical on all 12 runs | within 2.4e-4 px | within 1.5e-5 |
| WebGPU (Chrome) | the native CPU backend's, on all 12 runs | within 3.1e-4 px | |

The covisibility score agrees to 4 digits. Every intermediate tensor of the network is also compared with a
reference forward pass, written from the weights file alone, that matches the original.

With early stop (`min_covisibility` 0.8, decay 0, 0.2 and 0.5, which stop the pairs after layer 2, 4 or 8, or not
at all), every backend in both precisions stops each pair at the original's layer.

#### FP16

FP16 stores feature maps and weights as 16-bit floats and does its arithmetic on the GPU's matrix hardware.
Against the original, on the same 12 runs:

| Backend | Runs with identical matches | Otherwise | Confident points move by (median) |
|---|---|---|---|
| Metal | 11 of 12 | 38 of 39 matches the same | 0.005 to 0.034 px |
| CUDA | 9 of 12 | 1 match differs | |
| WebGPU (native) | 11 of 12 | 65 of 66 the same | 0.005 to 0.034 px |
| WebGPU (Chrome) | 7 of 12 | 1 or 2 matches differ; 5 of 70 on the hardest pair | |

On Metal and native WebGPU the covisibility score moves by at most 3.2e-3.

#### Settings and accuracy

The original network on 8 synthetic pairs (4 photos, each warped by a mild and a strong homography with a change
of brightness, so the truth is exact), 2048 RaCo keypoints per image. Errors in pixels of the original images,
about 1000 px wide, over every keypoint whose true position is inside the other image:

| Size | Layers | Median error | Within 1 px | Within 3 px | Matches | Correct (within 3 px) |
|---|---|---|---|---|---|---|
| 640 | 9 | 0.18 px | 99.2 % | 99.9 % | 1488 | 99.7 % |
| 512 | 9 | 0.20 px | 98.9 % | 99.8 % | 1475 | 99.5 % |
| 512 | 7 | 0.22 px | 98.4 % | 99.8 % | 1501 | 99.5 % |
| 512 | 5 | 0.33 px | 95.3 % | 99.8 % | 1568 | 99.5 % |
| 512 | 3 | 0.72 px | 68.8 % | 98.6 % | 1558 | 99.2 % |
| 384 | 9 | 0.40 px | 93.3 % | 99.5 % | 1490 | 99.2 % |
| 256 | 9 | 2.06 px | 15.5 % | 76.1 % | 1446 | 95.1 % |

These pairs are easier than real ones: read the table as trends. At 256 px a real pair with a large change of
scale drops from 70 matches to 10, which is why 384 px is the smallest size to use.

### Speed

Milliseconds per pair, from two described images and their keypoints to matches in host memory, 2048 keypoints
per image; best of 8 runs. "Describe" is per image, from 8-bit pixels in host memory.

On an M5 Pro (macOS 26), against the original under PyTorch (MPS) on the same GPU:

| Size, layers | Metal FP32 | pairs/s | PyTorch FP32 | pairs/s | Metal FP16 | pairs/s | PyTorch FP16 | pairs/s | WebGPU FP32 | pairs/s | WebGPU FP16 | pairs/s | CPU | pairs/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 512, 9 | 280 | 3.6 | 376 | 2.7 | 75 | 13 | 157 | 6.4 | 367 | 2.7 | 266 | 3.8 | 1115 | 0.90 |
| 512, 5 | 159 | 6.3 | 215 | 4.7 | 44 | 23 | 92 | 11 | 211 | 4.7 | 151 | 6.6 | 626 | 1.6 |
| 384, 9 | 120 | 8.3 | 167 | 6.0 | 34 | 29 | 82 | 12 | 156 | 6.4 | 116 | 8.6 | 485 | 2.1 |
| 384, 5 | 69 | 14 | | | 21 | 48 | | | 91 | 11 | 67 | 15 | 283 | 3.5 |
| Describe, 512 | 27 | 37 images/s | 39 | 26 images/s | 9 | 111 images/s | 39 | 26 images/s | 32 | 31 images/s | 25 | 40 images/s | 117 | 8.5 images/s |
| Describe, 384 | 16 | 63 images/s | 23 | 43 images/s | 5 | 200 images/s | 23 | 43 images/s | 21 | 48 images/s | 15 | 67 images/s | 75 | 13 images/s |

On an RTX 2070 Max-Q laptop (CUDA 13.2, PyTorch 2.15):

| Size, layers | CUDA FP32 | pairs/s | PyTorch FP32 | pairs/s | CUDA FP16 | pairs/s | PyTorch FP16 | pairs/s |
|---|---|---|---|---|---|---|---|---|
| 512, 9 | 343 | 2.9 | 629 | 1.6 | 133 | 7.5 | 207 | 4.8 |
| 512, 5 | 197 | 5.1 | 360 | 2.8 | 79 | 13 | 121 | 8.3 |
| 384, 9 | 146 | 6.8 | 249 | 4.0 | 56 | 18 | 97 | 10 |
| Describe, 512 | 36 | 28 images/s | 54 | 19 images/s | 14 | 71 images/s | 54 | 19 images/s |
| Describe, 384 | 21 | 48 images/s | 31 | 32 images/s | 8 | 125 images/s | 31 | 32 images/s |

WebGPU is native Dawn (using WebGPU subgroups and, in FP32, Dawn's `chromium_experimental_subgroup_matrix`
extension where supported; in Chrome on the same M5 Pro a pair takes 500 ms in FP32 and 335 ms in FP16 at 512 px
and 9 layers, about 140 and 95 ms at 384 px and 5 layers). The CPU backend runs on all cores of the M5 Pro
(using Accelerate's `cblas_sgemm` on Apple platforms, with a packed NEON/AVX2/scalar fallback elsewhere).

With early stop, a pair stopped after layer 2 costs about a quarter of a full one: 21 ms on Metal in FP16 and
70 ms on WebGPU in FP16, against 75 and 266 ms.

For comparison, FlexGlue's authors report 29 ms per pair on an RTX 4090.
