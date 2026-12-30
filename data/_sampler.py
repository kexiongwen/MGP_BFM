"""Native MGP Gibbs driver and initializations from Section 6.1."""

import numpy as np


NAME = "mgp"
PACKAGE = "mgp"
STARTS = {"ppca": "ppca", "standard_normal": "standard_normal"}
PPCA_RULE = "min(K, rank - 1)"
PPCA_INIT_SEED = None
MODEL = dict(K=50, nu=3., a1=2.1, a2=3.1, a_sigma=1., b_sigma=.3)
WIDTH = MODEL["K"]
CPU_DEFAULT = False


def sample(X, start, seeds, model):
    """GS_MGP consumes the prepared matrix directly, with no further scaling."""
    import mgp
    from mgp._gs import GS_MGP

    options = {} if start == "ppca" else {"init_seed": seeds["init_seed"]}
    previous = mgp.get_precision()
    try:
        if previous != "float32":
            mgp.set_precision("float32")
        out = GS_MGP(np.asarray(X, dtype=np.float32), **model, init_method=STARTS[start],
                     seed=seeds[start], **options, graph=False, verbose=False)
    finally:
        if previous != "float32":
            mgp.set_precision(previous)
    if out["seed"] != seeds[start] or out["initialization_method"] != STARTS[start]:
        raise ValueError("Unexpected MGP initialization or seed")
    info = out["initialization_info"]
    if start == "ppca" and info["initial_rank"] != min(model["K"], info["numerical_rank"] - 1):
        raise ValueError("Expected the native MGP PPCA dimension")
    if start == "standard_normal" and info["init_seed"] != seeds["init_seed"]:
        raise ValueError("Unexpected MGP initialization seed")
    return out["B"], out["sigma2"], out["sampling_sec"]
