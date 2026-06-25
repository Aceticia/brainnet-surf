# brainnet-surf

Recon-all-free, CPU-friendly cortical **surface** extraction. From a 1 mm T1w it emits
**genus-0, bank-clean** white / pial / mid surfaces — **no FreeSurfer, no CGAL, no GPU required.**

This is a trimmed, **self-contained fork** of [simnibs/brainnet](https://github.com/simnibs/brainnet)
(TopoFit) + the prediction subset of [simnibs/brainsynth](https://github.com/simnibs/brainsynth),
with the `cortech` (CGAL/meson) dependency replaced by a tiny CGAL-free stub. The pretrained TopoFit
weights are vendored, so a single `uvx` call runs end-to-end. See `NOTICE` for attribution (GPL-3).

## Use

```bash
uvx --python 3.12 --from git+https://github.com/Aceticia/brainnet-surf \
    brainnet-surf --i T1w.nii.gz --o OUTDIR --device cpu
```

Outputs in `OUTDIR`, per hemisphere `{lh,rh}`: `white`, `pial` (FreeSurfer geometry; each also as
`*.npz` with `v`,`f`), `*.sigma` (per-vertex uncertainty), and `registration`. Mid-surface =
`0.5*(white+pial)` (meshes are vertex-corresponded). Surfaces are in the input's world (acpc) space —
~0.4 mm to FreeSurfer, no realignment needed.

Options: `-c {t1w,synth}` `-r {1mm,random}` (use `-c synth -r random` = domain-randomized,
contrast-agnostic, for non-T1w / clinical scans), `--device {cpu,cuda}`, `--threads N`,
`--no-conform`, `--compile`.

## Why this fork (the fixes)

brainnet runs great on a GPU/Linux box but is awkward elsewhere. This fork bakes in:

1. **cortech removed.** brainnet imports `cortech` (a CGAL/meson C++ lib) but uses it *only* to write
   the output surface (`helpers/topofit.py:595`). The CGAL build is brittle on macOS arm64, so it's
   replaced by a stub whose `Surface.save()` calls `nibabel.freesurfer.write_geometry` (+ an `.npz`).
   **No CGAL, no Kaolin, no CUDA needed for inference.**
2. **brainsynth pinned + vendored** at the commit matching the brainnet v0.2 weights (upstream main
   drifted: `PredictionConfig` gained an `in_res` positional → `AssertionError: Got brain`).
3. **Trimmed** to the TopoFit surface-prediction path (removed training, evaluation, unused networks).
4. **Robust CLI** — correct argv ordering + `--hemi` default, CPU thread / inference-mode defaults,
   and an opt-in `--compile`.

### `--compile`

Opt-in. Compiles **only the U-Net** (static-shape 3D convs; the graph-deformation half stays eager to
avoid graph breaks) and **persists the TorchInductor cache** (`TORCHINDUCTOR_CACHE_DIR`, default
`~/.cache/brainnet-surf/torchinductor`, + FX-graph cache). Because `--conform` fixes the U-Net input
shape, the one-time compile is reused on every later call. Default off — for a single subject the
compile cost can exceed the gain, and MPS compile support is patchy.

## Quality

Validated on a bank-separation gate (HCP, n=5): opposite-bank pairs kept geodesically apart at the
mid-cortical depth = **keep@20 = 0.92 ± 0.01** (white 0.96), genus-0, ~0.4 mm to FreeSurfer — vs 0.09
for a raw marching-cubes mid-surface and ≤0.72 for any classical recon-all-free method.

## Note: surfaces only

brainnet produces **surfaces, not a parcellation**. If you need a cortical parcellation (e.g. for a
landmark/positional encoding) run SynthSeg alongside this tool.
