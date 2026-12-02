"""KAFS: feature selection that anchors data-driven rankings with an LLM prior over the feature names.

    from kafs import kafs
    top10 = kafs(X, y, names, k=10)                       # names of the 10 selected features, best first
    top10 = kafs(X, y, names, k=10, domain="...", group1="...", group0="...")   # asks the LLM for the prior first

    from kafs import KAFS, elicit                         # the same in two steps
    rec = elicit(names, key="my_task", kind="tabular", task="classification", domain="...", group1="...", group0="...")
    model = KAFS().fit(X, y, feature_names=names, prior=rec["mean"])
    model.selected_names(10)                              # names, best first; selected(10) gives the column indices

Without a prior the same calls run KAFS-data (the data rankings only). See README.md.
"""
from .core import KAFS, anchored_order, base_pools, detect_task, fused_score, kafs, stage_a
from .guard import route as name_route
from .prior import build_prompt, claude_cli, elicit, load_prior, mean_rule, openai_api, prior_vector

__version__ = "2.0.0"
__all__ = ["KAFS", "kafs", "anchored_order", "base_pools", "detect_task", "fused_score", "stage_a", "name_route",
           "build_prompt", "claude_cli", "elicit", "load_prior", "mean_rule", "openai_api", "prior_vector",
           "__version__"]
