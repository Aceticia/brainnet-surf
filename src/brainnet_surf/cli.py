"""brainnet-surf CLI: T1 -> genus-0 bank-clean white/pial/mid surfaces (recon-all-free, CPU-ok).

    brainnet-surf --i T1.nii.gz --o OUTDIR [--contrast t1w|synth] [--resolution 1mm|random]
                  [--device cpu] [--threads N] [--no-conform] [--compile]

Outputs per hemi {lh,rh}: FreeSurfer-geometry `white`/`pial` (+ `.npz` with v,f) and per-vertex
`.sigma`. mid = (white+pial)/2 (vertex-corresponded). The vendored brainnet writes surfaces directly
(cortech removed at the source); brainsynth is vendored at the v0.2-compatible commit.
"""
import argparse
import os
import sys


def _setup_inductor_cache():
    """Persist the TorchInductor compile cache across CLI calls so the one-time U-Net compile is
    reused on every subsequent run. MUST run before torch is imported. With --conform the U-Net
    input shape is fixed, so the cached FX graph hits on later subjects/processes."""
    cache = os.environ.setdefault(
        "TORCHINDUCTOR_CACHE_DIR",
        os.path.join(os.path.expanduser("~"), ".cache", "brainnet-surf", "torchinductor"),
    )
    try:
        os.makedirs(cache, exist_ok=True)
    except Exception:
        pass
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")   # cross-process artifact cache
    print(f"  [brainnet-surf] inductor cache dir: {cache}", file=sys.stderr)


def _compile_unet_only():
    """Monkeypatch TopoFit.from_pretrained to torch.compile ONLY model.unet (static-shape 3D convs,
    the compute-heavy, graph-break-free part). The graph-deformation half (index_reduce/scatter)
    stays eager. Default-mode compile so the artifact is reusable from the persistent cache.
    Best-effort: any failure falls back to eager and never breaks the run."""
    try:
        import torch
        import brainnet.networks as N

        orig = N.TopoFit.from_pretrained.__func__

        def patched(cls, *a, **k):
            model = orig(cls, *a, **k)
            try:
                model.unet = torch.compile(model.unet)  # default mode = cacheable across processes
                print("  [brainnet-surf] torch.compile(model.unet) enabled", file=sys.stderr)
            except Exception as e:
                print(f"  [brainnet-surf] compile(unet) failed, eager fallback ({e})", file=sys.stderr)
            return model

        N.TopoFit.from_pretrained = classmethod(patched)
    except Exception as e:
        print(f"  [brainnet-surf] could not enable compile ({e})", file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="brainnet-surf",
        description="Recon-all-free cortical surface extraction (brainnet/TopoFit), cortech-free.",
    )
    ap.add_argument("--i", "--input", dest="input", required=True,
                    help="Input T1w image (or a .txt list of images).")
    ap.add_argument("--o", "--output", dest="output", required=True,
                    help="Output directory (or a .txt list of directories).")
    ap.add_argument("--contrast", "-c", default="t1w", choices=["t1w", "synth"],
                    help="Pretrained model contrast (default t1w; 'synth' = contrast-agnostic).")
    ap.add_argument("--resolution", "-r", default="1mm", choices=["1mm", "random"],
                    help="Pretrained model resolution (default 1mm; pair 'synth random' for clinical).")
    ap.add_argument("--device", "-d", default="cpu", help="torch device (default cpu).")
    ap.add_argument("--threads", type=int, default=0,
                    help="CPU threads (default 0 = all cores). Ignored on GPU.")
    ap.add_argument("--no-conform", action="store_true",
                    help="Skip conforming to 1mm identity-RAS (input must already be conformed).")
    ap.add_argument("--compile", action="store_true",
                    help="Best-effort torch.compile of the U-Net only, with a persistent inductor "
                         "cache (one-time cost, reused across calls). Default off.")
    args = ap.parse_args(argv)

    if args.compile:
        _setup_inductor_cache()           # set inductor env BEFORE torch is imported

    if args.device == "cpu":              # safe perf defaults: use all cores + no autograd
        n = args.threads or (os.cpu_count() or 1)
        os.environ.setdefault("OMP_NUM_THREADS", str(n))
        import torch
        torch.set_num_threads(n)
        try:
            torch.set_grad_enabled(False)
        except Exception:
            pass

    if args.compile:
        _compile_unet_only()

    from brainnet.bin import predict

    # brainnet CLI: global opts FIRST, subcommand + its opts, then positionals (image, out_dir) LAST.
    # Omit --hemi -> default 'both' (its explicit choices are only lh/rh and would reject 'both').
    bargv = ["brainnet"]
    if not args.no_conform:
        bargv.append("--conform")
    bargv += ["--device", args.device, "topofit",
              "-c", args.contrast, "-r", args.resolution, args.input, args.output]
    sys.argv = bargv
    print(f"[brainnet-surf] brainnet {' '.join(bargv[1:])}", file=sys.stderr)
    predict.main()


if __name__ == "__main__":
    main()
