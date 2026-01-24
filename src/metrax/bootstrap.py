# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A bootstrap wrapper for computing standard errors of metrics."""

from typing import Any, Dict, List, Type

import flax
import jax
import jax.numpy as jnp
from clu import metrics as clu_metrics


def bootstrap_factory(
    metric_cls: Type[clu_metrics.Metric],
    resample_arg_names: List[str],
    init_kwargs: Dict[str, Any] | None = None,
    num_resamples: int = 1000,
    seed: int = 0,
) -> Type[clu_metrics.Metric]:
    """Factory that creates a bootstrap metric class for any given metric class.

    Args:
      metric_cls: The metric class to be wrapped (e.g., `metrax.RecallAtK`).
      resample_arg_names: A list of strings identifying the names of arguments
        in the metric's `from_model_output` method that should be collected
        and resampled (e.g., ['predictions', 'labels']).
      init_kwargs: A dictionary of keyword arguments to be passed to the
        `from_model_output` method of the wrapped metric class during resampling.
        This is useful for metrics that require additional configuration
        parameters (e.g., `k` for `RecallAtK`).
      num_resamples: The number of bootstrap resamples to perform.
      seed: The random seed for resampling.

    Returns:
      A new metric class that computes bootstrap estimates for the given metric.
    """

    @flax.struct.dataclass
    class BootstrapMetric(clu_metrics.Metric):
        """A metric that computes bootstrap estimates for a wrapped metric."""

        _resample_data: Dict[str, list[jax.Array]]
        _static_data: Dict[str, Any] = flax.struct.field(pytree_node=False)

        @classmethod
        def empty(cls) -> "BootstrapMetric":
            return cls(_resample_data={}, _static_data={})

        @classmethod
        def from_model_output(cls, **kwargs) -> "BootstrapMetric":
            """Stores all model outputs from a single batch."""
            resample_data = {}
            static_data = {}
            for k, v in kwargs.items():
                if k in resample_arg_names:
                    if v is not None:
                        resample_data[k] = [v]
                else:
                    static_data[k] = v
            return cls(_resample_data=resample_data, _static_data=static_data)

        def merge(self, other: "BootstrapMetric") -> "BootstrapMetric":
            """Merges data from two BootstrapMetric instances."""
            all_keys = set(self._resample_data.keys()) | set(
                other._resample_data.keys()
            )
            new_resample_data = {}
            for k in all_keys:
                new_resample_data[k] = self._resample_data.get(
                    k, []
                ) + other._resample_data.get(k, [])

            new_static_data = self._static_data.copy()
            new_static_data.update(other._static_data)

            return type(self)(
                _resample_data=new_resample_data, _static_data=new_static_data
            )

        def compute_parallel(self) -> Dict[str, jax.Array]:
            """
            Computes the mean and standard error of the metric via bootstrapping (in parallel).
            Faster than standard compute but uses more memory.
            """
            if not self._resample_data:
                return {"mean": jnp.array(jnp.nan), "std_err": jnp.array(jnp.nan)}

            concatenated_data = {
                k: jnp.concatenate(v) for k, v in self._resample_data.items()
            }

            first_key = list(concatenated_data.keys())[0]
            num_samples = concatenated_data[first_key].shape[0]
            key = jax.random.PRNGKey(seed)

            def compute_on_resample(indices: jax.Array) -> jax.Array:
                """Computes the wrapped metric on a single resampled dataset."""
                resampled_data = {k: v[indices] for k, v in concatenated_data.items()}
                final_kwargs = {
                    **resampled_data,
                    **self._static_data,
                    **(init_kwargs or {}),
                }
                metric_instance = metric_cls.from_model_output(**final_kwargs)
                return metric_instance.compute()

            keys = jax.random.split(key, num_resamples)
            indices_matrix = jax.vmap(
                lambda subkey: jax.random.randint(
                    subkey, (num_samples,), 0, num_samples
                )
            )(keys)

            metric_values = jax.vmap(compute_on_resample)(indices_matrix)

            return {
                "mean": jnp.mean(metric_values, axis=0),
                "std_err": jnp.std(metric_values, axis=0),
            }

        def compute(self) -> Dict[str, jax.Array]:
            """Computes the mean and standard error via sequential bootstrapping (serially)."""
            if not self._resample_data:
                return {"mean": jnp.array(jnp.nan), "std_err": jnp.array(jnp.nan)}

            concatenated_data = {
                k: jnp.concatenate(v) for k, v in self._resample_data.items()
            }

            first_key = list(concatenated_data.keys())[0]
            num_samples = concatenated_data[first_key].shape[0]
            key = jax.random.PRNGKey(seed)

            def scan_body(carry, subkey):
                """Processes a single bootstrap sample."""
                indices = jax.random.randint(subkey, (num_samples,), 0, num_samples)

                resampled_data = {k: v[indices] for k, v in concatenated_data.items()}
                final_kwargs = {
                    **resampled_data,
                    **self._static_data,
                    **(init_kwargs or {}),
                }
                metric_instance = metric_cls.from_model_output(**final_kwargs)
                metric_value = metric_instance.compute()

                return carry, metric_value

            keys = jax.random.split(key, num_resamples)

            _, metric_values = jax.lax.scan(scan_body, None, keys)

            return {
                "mean": jnp.mean(metric_values, axis=0),
                "std_err": jnp.std(metric_values, axis=0),
            }

    return BootstrapMetric
