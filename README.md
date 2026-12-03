# just-matching

Image matching (FlexGlue, LightGlue on ALIKED descriptors, LighterGlue on XFeat's) and covisibility with minimal dependencies, the
companion of [just-keypoints](../just-keypoints). No PyTorch, no ONNX Runtime at run time. Plan and status:
[PLAN.md](PLAN.md).

LightGlue (M9): `jmt match --model lightglue-aliked --kpts-a A.jkpt --kpts-b B.jkpt`, on every backend, with the
original's matches and its adaptive depth and width; 11 ms per pair on the M5 Pro (Metal FP16, 5 to 9 ms adaptive), 14 ms on the
RTX 2070 (CUDA FP16, 6 to 11 ms adaptive), 2048 keypoints per image. Its weights are Apache-2.0: `tools/fetch_lightglue.sh`, then
`jmt convert` (or `tools/export_weights.py --model lightglue-aliked`) and `-DJMT_EMBED_WEIGHTS=ON` to build them in.

LighterGlue (M10), XFeat's smaller LightGlue (6 layers, width 96, one head; verlab/accelerated_features,
Apache-2.0): `jmt match --model lightglue-xfeat` on just-keypoints' `xfeat` keypoints and 64-dim descriptors, on the
CPU, Metal, WebGPU and CUDA backends, with the original's matches; 12 ms per pair on the M5 Pro (Metal FP32, 5 ms
FP16), 9 ms on the RTX 2070 (CUDA FP32, 5 ms FP16), 2048 keypoints per image. Its weights (4.5 MB, `weights/lightglue-xfeat.jmtw`, with `weights/LICENSE-XFEAT`) are committed, so
`-DJMT_EMBED_WEIGHTS=ON -DJMT_EMBED_MODELS=lightglue-xfeat` builds them in without PyTorch; the fetch script gets
the original `xfeat-lighterglue.pt` to check them against.

> [!IMPORTANT]
> **Use [FlexGlue](https://github.com/cvg/FlexGlue) and [LightGlue](https://github.com/cvg/LightGlue).** This
> repository is a test bed for batching and GPU kernels, not a replacement for them. It adds nothing to them except
> speed: no new networks, training or weights, and only a subset of what they offer (inference, no training). Its one
> extra, the shortlist of pairs, is built from FlexGlue's own features. The methods, and the credit for them, are
> their authors'. For real work, FlexGlue and LightGlue are the libraries to depend on. LightGlue is not ported yet
> (PLAN.md, M9).

Status: the CPU reference backend and the Metal, CUDA and WebGPU backends work and reproduce the original
FlexGlue; WebGPU also runs in the browser (WebAssembly). On the 6 test pairs at two settings, in FP32, they return the same matches as the original;
predicted points agree within 0.0004 px. How to check this yourself, with the commands and their output:
[docs/reproducing.md](docs/reproducing.md).

Per pair at full settings (512 px, 9 layers, 2048 keypoints per image), against the original under
PyTorch on the same GPU:

| | jmt FP32 | pairs/s | PyTorch FP32 | pairs/s | jmt FP16 | pairs/s | PyTorch FP16 | pairs/s | describe per image, jmt FP32 / FP16 | images/s |
|---|---|---|---|---|---|---|---|---|---|---|
| M5 Pro, Metal | 0.30 s | 3.3 | 0.38 s | 2.6 | 0.079 s | 13 | 0.16 s | 6.2 | 29 / 10 ms | 34 / 100 |
| RTX 2070 Max-Q laptop, CUDA | 0.34 s | 2.9 | 0.63 s | 1.6 | 0.13 s | 7.5 | 0.21 s | 4.8 | 36 / 14 ms | 28 / 71 |

WebGPU (Dawn natively, Chrome in the browser) on the M5 Pro: see PLAN.md, M6. Covisibility levels 1 and 2
(which pairs to match, from the features alone) and the shortlist are in; level 3 is FlexGlue's own score,
with early stop on pairs it rejects, as in the original.

## Build

Needs CMake >= 3.16 and a C++17 compiler. Nothing else for the CPU backend. The Metal backend is built on
macOS (`-DJMT_METAL=OFF` to leave it out); it uses only Metal.framework and compiles its shaders at run time.
Its fast kernels need macOS 26 (Metal 4); on older systems it runs slower ones, with the same results in FP32.
The CUDA backend is built when a CUDA compiler is found (`-DJMT_CUDA=OFF` to leave it out); it needs only
the CUDA toolkit (nvcc and its runtime library), no cuBLAS or cuDNN. The WebGPU backend is built when
Dawn's prebuilt release is found (`-DJMT_WEBGPU=OFF` to leave it out); `tools/fetch_webgpu.sh` unpacks it
under `third_party/webgpu`, or point `JMT_DAWN_DIR` at it. Its kernels are WGSL, compiled at run time.

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release
```

The weights are not in the repository and are never distributed with it: the backbone is under Meta's DINOv3
License, which every user accepts by fetching FlexGlue's checkpoint from its authors. The library reads that file,
`flexglue.pth` (567 MB), directly, without PyTorch (`src/core/checkpoint.cpp`; `checkpoint_test` checks it gives
the tensors of the exported file bit for bit):

```sh
tools/fetch_upstream.sh                      # -> third_party/flexglue.pth, checked by sha256
python tools/export_weights.py               # optional: -> weights/flexglue.jmtw, the default of the tools and tests
```

### In the browser

With Emscripten and emdawnwebgpu from the same Dawn release (`tools/fetch_webgpu.sh browser`):

```sh
emcmake cmake -S . -B build/wasm -DCMAKE_BUILD_TYPE=Release -DJMT_BUILD_CLI=OFF -DJMT_BUILD_TESTS=OFF
cmake --build build/wasm      # -> build/wasm/web: jmt_wasm.js / .wasm, jmt.js, test.html, demo.html
```

`web/jmt.js` wraps the module (`create`, `describe`, `match`, and for covisibility `covisibility`, `level1`,
`shortlist`); it needs JSPI (Chrome, Edge). `create` takes the bytes of `flexglue.pth` or of a `.jmtw` file (the FP16
one is 284 MB, widened to float32 on load), or a URL. The test page compares the module with the native CPU backend on
the 6 test pairs, without and with early stop (`?settings=2,3` runs only the latter), then the shortlist of
their 10 images (`?shortlist=0` skips it):

```sh
python tools/web_testdata.py --out build/wasm/web/testdata
ln -s $PWD/weights/flexglue.jmtw build/wasm/web/
python -m http.server 8765 --directory build/wasm/web      # then open /test.html
```

The demo (`demo.html`) takes a set of images (12 samples in `web/samples`, or your own), shows the level-1
matrix and the shortlist, matches the kept pairs with early stop, and draws the matches of any pair with the
timings of each step. Its keypoints come from just-keypoints' WebAssembly module (RaCo, best 2048):
`tools/fetch_jkp_web.sh` downloads it from just-keypoints' site, pinned by sha256, into `third_party/jkp-web`, or
point `JMT_JKP_WEB_DIR` at the `build/wasm/web` of your own just-keypoints build; the build copies `jkp.js`, its
module and `raco.jkpw` into `web/jkp`. The
page never fetches FlexGlue's weights on its own: it links to FlexGlue's release, the user loads `flexglue.pth`
with its button or a drop, and the file is kept in the origin private file system only when they tick "Keep in
this browser" (unticking deletes it). For testing, `?weights=URL` fetches them
instead; `?run=1` runs on load when weights are at hand. The documentation site serves this page; see
[docs/README.md](docs/README.md).

## Python

```sh
pip install just-matching        # CPU; Metal on macOS
pip install just-matching-cu13   # or -cu12: CPU and CUDA, on Linux and Windows x86_64
```

```python
import just_matching as jmt

m = jmt.Matcher("aliked_lightglue.pth", backend="cuda")    # the released checkpoint, read without PyTorch
a = m.describe_keypoints(width_a, height_a, xy_a, desc_a)  # just-keypoints' aliked-n16 output
b = m.describe_keypoints(width_b, height_b, xy_b, desc_b)
r = m.match(a, b)                                          # r.idx (n, 2), r.score (n,)
```

The packages hold no weights: give `Matcher` the file. More, and where to get the weights, in
[bindings/python/README.md](bindings/python/README.md) (the PyPI page). The bindings are nanobind over the C API
(`bindings/python/src/module.cpp`); from a checkout, with `bindings/python/requirements.txt` installed:

```sh
pip install .                                                  # the CPU package from source
cmake -S . -B build/python -DJMT_BUILD_PYTHON=ON -DPython_EXECUTABLE=$(which python)
cmake --build build/python && ctest --test-dir build/python -R python_tests
```

Every merge to main publishes a release (`.github/workflows/release.yml`): the three packages, with the version
chosen by CI, the last release's patch bumped, or `project(VERSION)` in CMakeLists.txt when that is higher. See
PLAN.md, "Python package".

## Command line

Keypoints come from [just-keypoints](../just-keypoints); only their positions are used.

```sh
jkp extract a.jpg --model raco --no-covariance --no-ranker --out a.jkpt
jkp extract b.jpg --model raco --no-covariance --no-ranker --out b.jkpt
build/release/jmt match a.jpg b.jpg --kpts-a a.jkpt --kpts-b b.jkpt --out matches.jmtt
```

Options: `--backend cpu|metal|metal:fp16|cuda|cuda:fp16|webgpu|webgpu:fp16`, `--runs N` (report the fastest), `--batch N` (also
time N copies of the pair as one batch), `--weights FILE`, `--size N` (network input, default 512), `--layers N` (0..9, default 9),
`--filter T`, `--max-px D`, `--min-covisibility S`, `--early-stop D`, `--threads N`, `--dump-features`.

The pairs of a set of images worth matching, best first:

```sh
build/release/jmt shortlist images/*.jpg --k 10 --neighbours 2 --rerank --out pairs.jmtt
```

Options: `--k K` (partners kept per image by level 1, the mean feature vector; default 10), `--neighbours N`
(also the N next images in the order given), `--rerank` (score the kept pairs with level 2, a grid of points
through the layer-0 head and back), `--min-score S` (with `--rerank`, drop pairs below S), and `--backend`,
`--weights`, `--size`, `--threads`.

## C API

```c
#include "jmt/jmt.h"

jmt_config config;
jmt_config_default(&config);                 /* CPU, 512 px */
if (jmt_backend_available(JMT_BACKEND_METAL)) config.backend = JMT_BACKEND_METAL;
config.weights_path = "weights/flexglue.jmtw";
jmt_ctx* ctx = jmt_create(&config);

jmt_image ia = {pixels_a, width_a, height_a, 0, JMT_FORMAT_RGB8};
jmt_features* fa = jmt_describe(ctx, &ia);   /* once per image */
jmt_features* fb = jmt_describe(ctx, &ib);

jmt_matches m;
if (jmt_match(ctx, fa, xy_a, n_a, fb, xy_b, n_b, NULL, &m) == 0) {
  /* m.n matches: keypoint m.idx[2*i] of a with keypoint m.idx[2*i+1] of b, m.score[i];
     m.covisibility: probability that the two images show the same place */
}
jmt_features_free(fa); jmt_features_free(fb);
jmt_destroy(ctx);
```

Keypoints are `[n][2]` pixel coordinates with (0,0) at the centre of the top-left pixel, as just-keypoints
returns them.

For many pairs, `jmt_match_batch` takes an array of `jmt_pair` and fills an array of `jmt_matches`: the same
results, with the GPU kept busy while the host finishes each pair.

Which pairs to match, from the features `jmt_describe` already computed:

```c
jmt_shortlist_options so;
jmt_shortlist_options_default(&so);          /* k = 10 partners per image by level 1 */
so.rerank = 1;                               /* sort the kept pairs by level 2 */
jmt_pair_list pairs;
jmt_shortlist(ctx, features, n_images, &so, &pairs);   /* pairs.idx[2*i], pairs.idx[2*i+1], pairs.score[i] */

float s;
jmt_covisibility(ctx, fa, fb, 2, &s);        /* one pair, level 1 or 2 */

jmt_match_options mo;                        /* level 3: FlexGlue decides while matching */
jmt_match_options_default(&mo);
mo.min_covisibility = 0.8f;                  /* pairs below it get no matches */
mo.early_stop_decay = 0.2f;                  /* and stop after a few layers: m.stop_layer < 9 */
```

## Validation against the original

Step by step, with what each command prints and how to read it: [docs/reproducing.md](docs/reproducing.md).
In short:

```sh
python tools/compare.py a.jpg b.jpg --b "cmd:build/release/jmt match --backend metal" --save build/repro
diff build/repro/a-b.512x9.a.txt build/repro/a-b.512x9.b.txt   # the original's matches vs jmt's
tools/compare_all.sh metal                   # the 6 test pairs at two settings against the original
python tools/dump_golden.py a.jpg b.jpg      # then: cmake -S . -B build/release && ctest --test-dir build/release
```

## Licenses

Code in this repository: Apache-2.0 (`LICENSE`). FlexGlue's code and matcher weights are MIT (`weights/LICENSE-FLEXGLUE`);
its backbone weights are under the DINOv3 License (`weights/LICENSE-DINOv3.md`). No weights are committed, served
or bundled: users fetch `flexglue.pth` themselves.
`cli/stb_image.h` is public domain / MIT and is used only by the CLI.
