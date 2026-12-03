# NumPy reference of the selection rule

`ref_numpy.py` is an independent reimplementation of the prefill key-selection rule in plain NumPy (no torch), written as per-unit loops for
readability (entry point `ref_dispatch()`); it also reproduces the expansion draw of the PyTorch generator with NumPy's MT19937.
It was checked for identical packed order, expansion marks, selected pages, page counts, link counters and attended output against the
research harness on random CPU tensors. That equivalence test depends on the harness and is not included in this release (`GAPS.md`).
