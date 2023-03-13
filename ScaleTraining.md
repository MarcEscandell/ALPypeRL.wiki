# Scaling your training

To scale your training or **run more than 1 simulation** model at a time (in parallel) you will need an **exported version** of your AnyLogic model.

If you are using the `rllib` package, you can define how many simulation instances you want to execute in parallel by tunning the **rollouts** parameters:

```python
from alpyperl.examples.cartpole_v0.cartpole_env import CartPoleEnv
from ray.rllib.algorithms.ppo import PPOConfig


policy = (
    PPOConfig()
    .rollouts(
        num_rollout_workers=2,
        num_envs_per_worker=2,
        ignore_worker_failures=True,
        recreate_failed_workers=True,
        num_consecutive_worker_failures_tolerance=3
    )
    .environment(
        CartPoleEnv, 
        env_config={
            'run_exported_model': True,
            'exported_model_loc': './resources/exported_models/cartpole_v0'
        }
    )
    .build()
)

# [...]
```

The total number of simulation instances will be defined by `num_rollout_workers x num_envs_per_worker`.

In addition to that, you must enable `'run_exported_model': True` in the **environment** and point to the exported model folder `'exported_model_loc': './resources/exported_models/cartpole_v0'` in order for the parallel execution to take place.

Next, [evaluate your trained policy](https://github.com/MarcEscandell/alpyperl/wiki/Evaluation).
