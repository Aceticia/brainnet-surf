"""brainnet-surf: recon-all-free, CPU-friendly cortical surface extraction.

Trimmed, self-contained fork of simnibs/brainnet (TopoFit) + brainsynth's prediction subset,
modified to run without a CGAL/FreeSurfer toolchain:
  * cortech removed at the source (it was only used to *save* surfaces) -> no CGAL build
  * brainsynth vendored at the v0.2-compatible commit
  * robust CLI (argv ordering, --hemi default) + CPU thread/inference-mode defaults + opt-in compile
"""
__version__ = "0.1.0"
