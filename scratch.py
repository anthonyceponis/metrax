import metrax
import jax.numpy as jnp
from pprint import pprint

BootstrapPrecision = metrax.bootstrap_factory(
    metric_cls=metrax.Precision, resample_arg_names=["predictions", "labels"]
)
BootstrapAUC = metrax.bootstrap_factory(
    metric_cls=metrax.AUCROC,
    resample_arg_names=["predictions", "labels"],
    init_kwargs={"num_thresholds": 100},
    num_resamples=1000,
    seed=42,
)

precision_with_se = BootstrapPrecision.empty()
auc_with_se = BootstrapAUC.empty()

predictions = jnp.array([0.9, 0.2, 0.85, 0.7])
labels = jnp.array([1, 0, 1, 1])

precision_with_se = precision_with_se.merge(
    BootstrapPrecision.from_model_output(
        predictions=predictions, labels=labels, threshold=0.8
    )
)

pprint(precision_with_se.compute())
