# About this modification

This modified build of the VapourSynth RIFE plugin focuses on MVTools-compatible motion-vector export.

It exports motion vectors in the same binary frame-property format used by MVTools:

- `MVTools_MVAnalysisData`
- `MVTools_vectors`

That makes it possible to feed RIFE-derived motion into MVTools consumers such as `mv.Mask`, `mv.Flow`, or `mv.Degrain*`.

Interpolation is no longer part of this fork. Use the unmodified upstream RIFE plugin when you want frame interpolation output.

## NCNN build variants

`build_rmv.bat` builds two independently cached plugin variants:

- `build\rifemv.dll` uses the patched current NCNN commit and registers `rmv`.
- `build_stable\rifemv_stable.dll` uses the original unmodified pinned NCNN commit and registers `rmv_stable`.

Both DLLs can be loaded simultaneously. The examples below use the current `rmv` namespace; substitute `rmv_stable` to run the stable backend. The stable build retains CPU-side `perf_stats` measurements but reports `gpu_timestamps_available=false` because the original NCNN timestamp interface is available only when global NCNN benchmarking is enabled.

## What this build adds

- `rmv.RIFEMV(...)`
  Returns both backward and forward vector clips from one inference pass.

- `rmv.CropGrid(...)`
  Crops MVTools-compatible vector clips and matching `mv.Super` clips on the vector block-step grid.

## Important limitations

- Motion-vector export supports `rife-v3.1`, `rife-v3.9`, and `rife-v4.2+` model families.
- Legacy `rife-v4` as well as `rife-v4.0` and `rife-v4.1` are not supported for motion-vector export.
- Motion-vector APIs accept either constant-format `RGBS` or constant-format `YUV`. Non-`RGBS` `YUV` input is converted internally to `RGBS` for RIFE inference.
- MVTools metadata is derived from the main `clip` before RGB conversion. Match its chroma subsampling to the downstream clip and `mv.Super`. For example, pass YUV420 directly when degraining YUV420; vectors generated from RGBS describe unsubsampled chroma.
- The main `clip` is always used for RIFE motion estimation. The optional `sad_clip` is only used as the source-sized reference signal for synthetic SAD calculation and must match `clip` width, height, and frame count.
- Vector clips are `Gray8` carrier clips with black pixel planes. Motion vectors and SAD data live in frame properties.
- Frames without a valid reference still export invalid MVTools vectors as before.
- Exported motion-vector frames can optionally include SAD summary frame properties `RMV_AvgSad`, `RMV_MaxSad`, and `RMV_MinSad` (controlled by `sad_stats`), and motion-summary frame properties `RMV_AvgAbsDx`, `RMV_AvgAbsDy`, `RMV_AvgAbsMotion`, and `RMV_PanAmount` (controlled by `motion_stats`). `RMV_PanAmount` is the source-pixel magnitude of the median signed frame motion vector, which is intended to track coherent panning/camera translation better than local object motion.
- Do not resize or colorspace-convert the exported vector clips after creation. Use `rmv.CropGrid(...)` when a vector clip and matching `mv.Super` clip need a metadata-aware crop.

## Motion-vector arguments

- `sad_clip`
  Optional source-sized reference clip used for synthetic SAD calculation.
  Default: omitted, which uses `clip`.
  `clip` still supplies RIFE motion estimation, output geometry, and MVTools metadata. Use `sad_clip` when SAD should be measured against a different signal than the one used for motion estimation.
  `sad_clip` must have the same width, height, and frame count as `clip`, and must be constant-format `RGBS` or constant-format `YUV`.

- `flow_scale`
  Scales the image before flow estimation and rescales vectors back to the original image coordinates.  
  `flow_scale` replaces the `uhd` bool parameter used in the original plugin. To match the old behavior, use `0.5` for `uhd=True` or `1.0` (default) for `uhd=False`.
  Accepted values are restricted to: `0.25`, `0.5`, `1.0`, `2.0`, `4.0`.

- `res_scale`
  Motion-vector clip-resize factor applied before RIFE flow inference.
  Default: `1.0`.
  The plugin rescales the RGBS inference clip to `round(width * res_scale)` by `round(height * res_scale)` and runs RIFE flow on that resized clip. Motion-vector reduction then happens on an internal block lattice derived from the inference size, and only the final block vectors are scaled back to original-image coordinates for SAD computation and MVTools export.
  This means `blksize_x`, `blksize_y`, `overlap_x`, `overlap_y`, `hpad`, and `vpad` always operate on the original clip geometry, so a given block-size configuration always produces the same block grid regardless of `res_scale`.
  Example: use `res_scale=0.5` to run a 2160p clip internally at about 1080p without changing MVTools block size.

- `cpu_flow_resize`
  Debug control for the internal resize path used by motion-vector export.
  Omit this argument for automatic behavior (GPU resize when available, CPU fallback on failure).
  `False` (`0`) forces the GPU resize path only.
  `True` (`1`) forces the CPU resize fallback path.

- `gpu_mode`
  Manual export backend used by `RIFEMV` after RIFE has produced optical flow.
  Default: `0`.
  Accepted values:
  - `0` (`cpu`) reads dense flow back to CPU and performs block reduction, vector conversion, SAD, stats, and blob packing on CPU. This is the safest compatibility path.
  - `1` (`gpu_flow_reduce`) performs dense-flow-to-block-flow reduction on GPU, then reads back compact per-block flow. CPU still performs vector conversion, SAD, stats, and blob packing.
  - `2` (`gpu_full`) performs flow reduction, vector conversion, clamping, and raw SAD on GPU (`chroma=0`: luma SAD, `chroma=1`: RGB SAD, or weighted synthetic Y/Cb/Cr SAD when `sad_y` or `sad_uv` is provided), then reads back compact vector arrays. CPU computes stats and packs MVTools blobs.
  - `3` (`gpu_full_packed`) performs the same work as `gpu_full`, but packs each vector into signed 16-bit X/Y components plus a 32-bit raw SAD, halving readback while preserving the final MVTools blob format.
  - `2` and `3` retain up to eight recent raw inputs per RIFE instance in GPU memory, avoiding repeated uploads for overlapping temporal pairs.
  `2` (`gpu_full`) and `3` (`gpu_full_packed`) are currently limited to source-sized inference (`res_scale=1.0`). Mode `3` also requires every frame-bound-clamped vector component to fit signed 16-bit storage. There is no automatic fallback; unsupported configurations fail instead of silently switching backend.
  String values are not accepted.
  See [GPU export modes](gpu-modes.md) for details and tradeoffs.

- `fp16_upload`
  Default: `False` (FP32). Pack RGB samples into FP16 on the CPU before upload, halving the sample storage and transfer size without enabling FP16 arithmetic.
  Requires AVX and F16C on the CPU and Vulkan FP16 storage enabled for the GPU and model.
  In GPU modes 2 and 3, SAD also reads FP16 samples, including for a separate `sad_clip`. Rounding can change SAD and which vector wins. Modes 0 and 1 still compute SAD from the original CPU frames.

- `shared_flow_inflight`
  Global in-flight cap for motion-vector flow inference shared across filter instances on the same GPU.
  Default: GPU compute queue count.
  Lower values can reduce CPU contention; higher values can increase throughput on some setups.
  When explicitly set, local admission is relaxed to at least this value (`max(gpu_thread, shared_flow_inflight)`) so the shared cap remains the primary limiter.

- `shared_luma_cache`
  Controls whether source-frame luma planes are shared across compatible filter instances.
  Default: `True`.
  `True` / `1` enables automatic sharing for the same logical source clip when synthetic SAD is computed from luma.
  `False` / `0` disables cross-instance sharing and keeps only the local per-instance cache.
  This is only relevant when `chroma=0`.
  Automatic sharing is additionally scoped by the SAD source clip identity, `bits`, and, for YUV input, the explicit `matrix_in_s` / `range_in_s` override state. In props-driven conversion mode, sharing assumes stable `_Matrix` and `_Range` frame properties for that clip.

- `shared_packed_cache`
  Controls whether packed RGB frames for inference and GPU SAD are shared across compatible filter instances.
  Default: `True`.
  `True` / `1` enables cross-instance sharing for the same logical source clip and inference setup.
  `False` / `0` keeps packed-frame reuse local to the current filter instance only.
  Automatic sharing is scoped by source clip identity, packed dimensions, upload precision, cache capacity and, for YUV input, the explicit `matrix_in_s` / `range_in_s` override state. In props-driven conversion mode, sharing assumes stable `_Matrix` and `_Range` frame properties for that clip.

- `packed_cache_mib`
  Memory budget (MiB) for packed inference-frame cache entries.
  Default: `256`.
  Must be greater than `0`.
  Modes 2 and 3 split the CPU packing budget between inference and SAD when a distinct `sad_clip` is supplied. Each cache holds at least two frames. Passing `sad_clip=clip` reuses the inference inputs.

- `blksize_x`, `blksize_y`
  Exported MVTools block size on each axis.
  Default: `blksize_x=16`, `blksize_y=blksize_x`.

- `overlap_x`, `overlap_y`
  Exported MVTools overlap on each axis.
  Default: `overlap_x=blksize_x // 2`, `overlap_y=blksize_y // 2`.

- `pel`
  MVTools pel value written to metadata and used for vector scaling.
  Default: `1`.

- `delta`
  Temporal distance written to `nDeltaFrame` in the MV metadata for `RIFEMV`.
  Default: `1`.

- `bits`
  Synthetic bit depth used when computing exported SAD values.
  Default: `8`.
  Leaving this at `8` keeps exported SAD on an 8-bit scale regardless of source clip bit depth.
  Set a higher value only if you explicitly want larger SAD values that track a higher-bit-depth scale.
  This also sets the exported MVTools `bitsPerSample` metadata so downstream filters scale `thsad` and `thscd1` against the same SAD range.

- `sad_y`, `sad_uv`
  Optional synthetic Rec.709 Y/Cb/Cr SAD sensitivity multipliers for `RIFEMV` `gpu_mode=2` and `gpu_mode=3`.
  Default: omitted, preserving the existing luma/RGB SAD behavior exactly.
  If either value is provided, missing values default to `1.0`, `chroma=1` is required, and SAD is computed as weighted Y plus weighted Cb/Cr instead of RGB-channel SAD.
  Use `sad_uv=0` for weighted luma-only scoring through the GPU-full path.

- `sad_stats`
  Controls whether SAD summary frame properties are computed and attached.
  Default: `False`.
  If enabled, `RMV_AvgSad`, `RMV_MaxSad`, and `RMV_MinSad` are attached.

- `motion_stats`
  Controls whether motion summary frame properties are computed and attached.
  Default: `False`.
  If enabled, `RMV_AvgAbsDx`, `RMV_AvgAbsDy`, `RMV_AvgAbsMotion`, and `RMV_PanAmount` are attached.

- `matrix_in_s`
  Input matrix override used when the MV API receives a non-`RGBS` `YUV` clip and performs internal conversion to `RGBS`.
  Default: `None`.
  When omitted, conversion uses the `_Matrix` frame property from the clip being converted. When specified, the value overrides `_Matrix` for both `clip` and `sad_clip` conversion. If a YUV clip has no usable `_Matrix` property, pass an explicit value.

- `range_in_s`
  Input range override used for that same internal `YUV` -> `RGBS` conversion.
  Default: `None`.
  When omitted, conversion uses the `_Range` frame property from the clip being converted. If only the deprecated `_ColorRange` property is present, it is converted to `_Range` first (`_ColorRange=1` limited becomes `_Range=0`, `_ColorRange=0` full becomes `_Range=1`). If both properties exist, `_Range` has priority. When specified, the value overrides range props for both `clip` and `sad_clip` conversion. If a YUV clip has no usable range property, pass an explicit value.

- `hpad`, `vpad`
  Reference padding for vector clamping. Match the corresponding `mv.Super` settings.
  The grid starts at (0, 0) and includes only complete blocks within the visible frame. Padding does not change the block count. On each axis the count is `(size - overlap) // (block_size - overlap)`.

- `block_reduce`
  Controls how dense RIFE flow is reduced to one block vector.
  `0` = center sample.
  `1` = average over the whole block.
  Default: `1`.

- `candidates`
  Default: `1` (original RIFE vector). In GPU modes 2 and 3, `2` also evaluates the difference between the two predicted flow fields, and `3` additionally evaluates zero motion.
  Each direction keeps the lowest-SAD candidate, preferring the first on ties. Extra candidates use the same inference pass.

- `refine`
  Default: `False`. GPU modes 2 and 3 can check the four positions one pixel right, left, down and up from the winning vector. Only a strictly lower SAD changes the vector. Works with any `candidates` setting.

- `stages`
  Default: `0` (full model). RIFE 3.1 also accepts `3` (full inference) or `2` (skip the final network refinement stage). Two stages trade motion accuracy for speed without changing the block grid or SAD source. This setting applies to the current call only.

- `chroma`
  If enabled, synthetic SAD includes all RGB channels by default. Otherwise it uses luma only.
  When `sad_y` or `sad_uv` is provided with `gpu_mode=2` or `gpu_mode=3`, this must be enabled and SAD uses weighted synthetic Y/Cb/Cr instead of RGB-channel SAD.

## `rmv.CropGrid`

`CropGrid` crops MVTools-compatible vector clips and matching `mv.Super` clips without leaving stale dimensions in their frame properties.

### Signature

```python
cropped = core.rmv.CropGrid(clip, left=0, right=0, top=0, bottom=0, vectors=None)
```

`left`, `right`, `top`, and `bottom` are not pixel counts. They are counts of vector block steps:

```text
step_x = nBlkSizeX - nOverlapX
step_y = nBlkSizeY - nOverlapY
```

For example, with `blksize_x=16` and `overlap_x=8`, `left=2` removes two vector columns and crops 16 pixels from the carrier clip.

For vector clips, pass the vector clip as `clip`:

```python
mvbw_crop = core.rmv.CropGrid(mvbw, left=1, right=1)
mvfw_crop = core.rmv.CropGrid(mvfw, left=1, right=1)
```

For `mv.Super` clips, pass the Super clip as `clip` and a matching vector clip as `vectors` so `CropGrid` can derive the block step. The vector clip may be either the original matching vector clip or the vector clip after applying the same `CropGrid` crop:

```python
sup_crop = core.rmv.CropGrid(sup, left=1, right=1, vectors=mvfw)
```

`CropGrid` v1 supports single-level vector clips, which matches the output from this plugin's `RIFEMV` function. Native multi-level MVTools vector clips are rejected.

## `rmv.ScaleGrid`

`ScaleGrid` rescales the vectors and SAD values in a single-level MVTools vector clip. By default it also rescales the MVTools geometry metadata and the black carrier clip so the result can be used with a matching clip at another resolution.

### Signature

```python
scaled = core.rmv.ScaleGrid(clip, scale_x=None, scale_y=None, sad_scale=None, scale_meta=True, scale_clip=True, strict=True)
```

At least one of `scale_x`, `scale_y`, or `sad_scale` must be supplied. If only one geometric scale is supplied, it is used for both axes. If only `sad_scale` is supplied, both geometric scales remain `1.0`.

`sad_scale=None` multiplies SAD by `scale_x * scale_y`, approximating the change in block area. An explicit `sad_scale` replaces that automatic multiplier. Area scaling keeps SAD magnitude approximately calibrated for the larger or smaller block, but SAD measured from a lower-resolution signal cannot reproduce detail from the target-resolution image.

`scale_meta=True` scales source dimensions, block size, overlap, and padding in `MVTools_MVAnalysisData`. `scale_clip=True` scales the dummy carrier dimensions. These controls are independent; disabling either can intentionally produce metadata or carrier dimensions that no longer match each other.

`strict=True` requires the scaled block size to be one supported by MVTools: `4x4`, `8x4`, `8x8`, `16x2`, `16x8`, `16x16`, `32x16`, `32x32`, `64x32`, `64x64`, `128x64`, or `128x128`. Strict overlap cannot exceed half the corresponding block size. With `strict=False`, any integral block size of at least `2x2` is accepted as long as overlap remains smaller than the block.

Fractional scale factors are accepted only when the scaled dimensions, block geometry, and padding are sufficiently close to integers. The vector count does not change, so configure the low-resolution analysis block geometry to produce the grid needed at the target resolution. For example, a `2x` conversion from 1080p analysis to 4K target geometry can use `8x4` blocks with `4x2` overlap during analysis and expose them as `16x8` blocks with `8x4` overlap afterward:

```python
analysis = core.resize.Bicubic(clip, width=1920, height=1080)
mvbw_small, mvfw_small = core.rmv.RIFEMV(
    analysis,
    model_path=rife_mdl,
    gpu_mode=3,
    blksize_x=8,
    blksize_y=4,
    overlap_x=4,
    overlap_y=2,
)

mvbw = core.rmv.ScaleGrid(mvbw_small, scale_x=2.0)
mvfw = core.rmv.ScaleGrid(mvfw_small, scale_x=2.0)
```

SAD-only adjustment leaves geometry and carrier dimensions unchanged:

```python
mvfw = core.rmv.ScaleGrid(mvfw, sad_scale=0.75)
```

## `rmv.RIFEMV`

`rmv.RIFEMV` exports both motion-vector directions for one configured temporal distance.

### Signature

```python
mvbw, mvfw = core.rmv.RIFEMV(clip, model_path=..., sad_clip=None, gpu_id=default_gpu, gpu_thread=2, shared_flow_inflight=None, shared_luma_cache=True, shared_packed_cache=True, packed_cache_mib=256, flow_scale=1.0, res_scale=1.0, cpu_flow_resize=None, gpu_mode=0, perf_stats=False, blksize_x=16, blksize_y=None, overlap_x=None, overlap_y=None, pel=1, delta=1, bits=8, sad_y=None, sad_uv=None, sad_stats=False, motion_stats=False, matrix_in_s=None, range_in_s=None, hpad=0, vpad=0, block_reduce=1, chroma=0, candidates=1, refine=False, stages=0, fp16_upload=False)
```

### Return value

`RIFEMV` returns `clip:vnode[]` with this ordering:

```python
mvbw, mvfw = core.rmv.RIFEMV(...)
```

- first output: backward vectors
- second output: forward vectors

`cpu_flow_resize`:
- omitted = automatic (GPU resize with CPU fallback)
- `0`/`False` = force GPU resize
- `1`/`True` = force CPU resize

`perf_stats` enables per-filter performance timing. When enabled, a summary is printed to `stderr` when the filter instance is freed (end of clip processing). The current build reports `gpu_timestamps_available=true`; the stable build reports `gpu_timestamps_available=false` and omits the Vulkan timestamp fields while retaining the CPU-side fields.

`perf_stats` now reports:
- `semaphore_wait_ms` total wait
- `local_wait_ms` wait on per-filter `gpu_thread` limiter
- `shared_wait_ms` wait on the cross-instance `shared_flow_inflight` limiter
- `flow_readback_mib` and `flow_readback_avg_mib` GPU-to-CPU readback size
- `flow_reduce_record_ms` GPU command recording time for `gpu_flow_reduce`
- `flow_vector_record_ms` GPU command recording time for `gpu_full` and `gpu_full_packed`
- `gpu_upload_ms`, `gpu_preproc_ms`, `gpu_inference_ms`, `gpu_flow_resize_ms`, `gpu_flow_reduce_ms`, `gpu_flow_vector_ms`, and `gpu_readback_ms` Vulkan timestamp durations for the major GPU stages
- `gpu_total_ms` Vulkan time from the start of input upload through completion of output readback
- `gpu_input_cache_hits`, `gpu_input_cache_misses`, and `gpu_input_cache_wait_ms` reuse counts and per-instance cache-admission wait for the bounded GPU-resident input cache used by `gpu_full` and `gpu_full_packed`
- `packed_cache_hits` and `packed_cache_misses` packed inference-frame cache reuse counters
- `packed_build_ms` and `packed_wait_ms` packed-frame build and cache-contention wait time
- `pair_carrier_ms`, `pair_property_ms`, `sad_packed_build_ms`, `output_frame_alloc_ms`, and `output_property_ms` CPU time spent materializing internal/public carrier frames and their properties

### Recommended usage

```python
mvbw, mvfw = core.rmv.RIFEMV(clip, model_path=rife_mdl)

mask = core.mv.Mask(clip, mvfw, kind=5, ml=100.0)
```

To use a different signal for SAD without changing motion estimation or MVTools metadata, pass `sad_clip`:

```python
sad_ref = core.resize.Bicubic(clip, format=vs.RGBS)
mvbw, mvfw = core.rmv.RIFEMV(clip, model_path=rife_mdl, sad_clip=sad_ref)
```

### Example with Degrain1

```python
sup = core.mv.Super(clip, pel=1, hpad=0, vpad=0, levels=1)
mvbw, mvfw = core.rmv.RIFEMV(clip, model_path=rife_mdl, pel=1, hpad=0, vpad=0)

den = core.mv.Degrain1(clip, sup, mvbw, mvfw, thsad=500, sad_center=1, sad_center_floor=0.15)
```

When using MVTools consumers that depend on `pel`, `hpad`, or `vpad`, keep those values aligned between `mv.Super(...)` and the RIFE exporter.

`sad_center=1` changes only Degrain's per-block reference weighting. It computes a luma SAD after subtracting each matched block's mean luma difference, which keeps broad illumination changes from giving clean vectors zero weight. Scene detection still uses the original vector SAD, so `thscd1` and `thscd2` retain their usual behavior.

`sad_center_floor` defaults to `0.0` and is limited to `[0.0, 1.0]`. It applies a lower bound derived from the original vector SAD: `0.0` uses the centered score capped at raw SAD, while `1.0` restores native SAD weighting. A positive floor requires `sad_center=1`.

The super clip must include luma when `sad_center=1`. The output frame properties `MVTools_SADCenterAvg` and `MVTools_SADCenterMax` report the aggregate effective weighting SAD in MVTools' 8x8, 8-bit-equivalent threshold space.

## Multiple temporal distances

Run one `RIFEMV` instance for each temporal distance you need:

```python
bw1, fw1 = core.rmv.RIFEMV(clip, model_path=rife_mdl, delta=1)
bw2, fw2 = core.rmv.RIFEMV(clip, model_path=rife_mdl, delta=2)
bw3, fw3 = core.rmv.RIFEMV(clip, model_path=rife_mdl, delta=3)
```

### Example with Degrain2

With RIFE 3.1, you can keep full inference for delta 1, use two stages for delta 2 and refine both sets of vectors on the GPU:

```python
sup = core.mv.Super(clip, pel=1, hpad=0, vpad=0, levels=1)
opts = dict(model_path=rife_mdl, gpu_mode=2, candidates=3, refine=True)
bw1, fw1 = core.rmv.RIFEMV(clip, delta=1, **opts)
bw2, fw2 = core.rmv.RIFEMV(clip, delta=2, stages=2, **opts)

den = core.mv.Degrain2(clip, sup, bw1, fw1, bw2, fw2, thsad=500)
```

## Practical notes

- Use `block_reduce=1` as the default starting point for degraining.
- You can pass YUV clips directly; internal conversion to RGBS is done automatically for MV inference.
- MVTools metadata always comes from the main `clip`.
- Keep `pel`, `hpad`, and `vpad` consistent with the `mv.Super` clip you use downstream.
- If a function only needs one direction, call `rmv.RIFEMV(...)` and use either `mvbw` or `mvfw`.
- If you need both directions for delta 1, prefer `rmv.RIFEMV(...)`.
- If you need several temporal distances, run one `rmv.RIFEMV(...)` instance for each `delta`.

## Summary

This fork is now dedicated to exporting MVTools-compatible motion vectors from RIFE optical flow.

The key idea is:

- RIFE still runs on `RGBS` internally (with optional automatic YUV -> RGBS conversion in MV APIs)
- MVTools still consumes its own vector-clip format
- this build bridges the two by exporting MVTools-compatible binary vector properties

Use the upstream RIFE plugin for interpolation and this fork for MVTools workflows.
