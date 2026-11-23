"""taqasim_v3: factorized pitch/duration representation with tempo conditioning.

Self-contained (numpy + torch only) so the training code runs unchanged on Colab GPUs.
Built from the frozen taqasim_v1 export; reuses the v1 split identities; never reads test
performances. v1/v2 checkpoints are incompatible with this vocabulary by design.
"""
