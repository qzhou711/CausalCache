# BAC reference snapshot

Source: https://github.com/ky-ji/BAC

Commit: `82029a6fb0573fd07f4b26088219b0eb5ccc5a67`.

The Python files and LICENSE are unmodified copies used for algorithm parity
tests. Our FastWAM adapter is in `../bac.py`; it is an architecture
adaptation, not the original Diffusion Policy implementation.

ACS `num_caches` counts real refresh steps. BUA adds refreshes to selected
upstream branches from same/deeper FFNs. Neither implies an exact whole-layer
cached-block budget in FastWAM.
