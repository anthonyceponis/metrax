import jax
import jax.numpy as jnp
from src.metrax.ranking_metrics import RecallAtK
from src.metrax.base import Average
from src.metrax.bootstrap import bootstrap_factory

# Array of k values
ks = jnp.array([1, 5, 10])

BootstrapRecallAtKs = bootstrap_factory(
    metric_cls=RecallAtK,
    resample_arg_names=["predictions", "labels"],
    init_kwargs={"ks": ks},
    num_resamples=1000,
    seed=42,
)

BootstrapAverage = bootstrap_factory(
    metric_cls=Average,
    resample_arg_names=["values"],
    num_resamples=1000,
    seed=42,
)

# Dummy data
rng = jax.random.PRNGKey(777)
n_samples, n_classes = 8, 12
logits = jax.random.normal(rng, (n_samples, n_classes))
predictions = jax.nn.softmax(logits, axis=-1)  # Use softmax for probabilities

true_classes = jax.random.randint(rng, (n_samples,), 0, n_classes)
labels = jax.nn.one_hot(true_classes, n_classes)  # One-hot for single-label

# create
recall_metric = BootstrapRecallAtKs.from_model_output(
    predictions=predictions, labels=labels
)
average_metric = BootstrapAverage.from_model_output(values=predictions[:, -1].squeeze())

# compute
recall_result = recall_metric.compute()
average_result = average_metric.compute()

for name, result in [("recall", recall_result), ("average", average_result)]:
    print("Metric:", name)
    print("Mean:", result["mean"])  # Should be array [recall@1, recall@5, recall@10]
    print("Std Err:", result["std_err"])  # Matching array
    print("---------")
