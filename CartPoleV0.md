# How to train your first policy. The CartPole-v0 example.

> You may find the source code of the _CartPole-v0_ [here](https://github.com/MarcEscandell/ALPypeRL/tree/main/alpyperl/examples/cartpole_v0).

In this page, you will learn how to setup the _python_ script where the _RL policy_ is going to be trained. It is important to note that, although any RL framework compatible with [OpenAI Gymnasium](https://gymnasium.farama.org/) can be used, the majority of ALPypeRL has been build around [ray rllib](https://docs.ray.io/en/latest/rllib/index.html) (or only tested on that environment). _rllib_ is an open source library for reinforcement learning that is in constant development and offers great support as it has a big community of users. Please raise a request if you think ALPypeRL should support other RL packages.

In summary, in any _RL experiment_ that you build using ALPypeRL, you should be:

* Creating an **Action and Observation space** custom to your simulation.
* Wrapping your **simulation environment** within the **AnyLogicEnv**. Remember to call `super(CartPoleEnv, self).__init__(env_config)` at the end of your `CustomEnv`.
* Configuring your policy and starting your **trainning**.
* Tracking your training progress.

Further details on the actual AnyLogic implementation of the _CartPole-v0_ can be found down below:

* The **CartPole-v0 implementation** in AnyLogic.

## Create an _Action_ and _Observation_ spaces

This is the most _tailored-to-the-problem_ step that you will be asked to specify in your _python script_. Everything else most likely will be aplicable to any other experiment.

### Action space

The **action space** represents the range of options for the RL agent to play with when deciding what to do. They are inherited from _OpenAI Gymnasium_. You should check their [documentation](https://gymnasium.farama.org/api/spaces/) for more details. At this point in time, ALPypeRL can only support the following types (which in most of the cases, should be enough):

* **Discrete**. It supports a range of _discrete_ or _integer_ values. In general, this can then be translated into specific actions in the simulation model. Using the _CartPole-v0_ example, this model can process 2 actions under the indices of `0` and `1`. `0` represents a single force that is being applied from _left to right_ and `1` the opposite, from _right to left_. Both with equal intensity. In [CartPole-v1](https://github.com/MarcEscandell/alpyperl/wiki/CartPoleV1) you will be able to learn how to apply a continuous force (any value within a range). For further details, visit [spaces.Discrete](https://gymnasium.farama.org/api/spaces/fundamental/#gymnasium.spaces.Discrete).

* **Box**. It allows you create a range of values which can be `1` or `n-dimension`. In this case, the index of the array represent a value of a controller in the simulation. For example, in _CartPole-v1_ it refers to the intensity of the force. Such force can take any value in between `-1` and `1`. The sign of the value defines the direction of the force. In the [CartPole-v2](https://github.com/MarcEscandell/alpyperl/wiki/CartPoleV2) example, we have separated the action space into a `2-dimension` array where the first index of the array represents the intensity of the force applied on the left (ranging from `-1` to `0`) and the second index of the array stands as the intensity of the force applied on the right (any value between `0` and `1`). From a technical point of view, it is not the right approach (recommended to just use a single range). But it does prove the ALPypeRL capability. For further details, visit [spaces.Box](https://gymnasium.farama.org/api/spaces/fundamental/#gymnasium.spaces.Box).


### Observation space

The observation space is the information that the RL policy will receive (what it can _see_) from the simulation. You could think that the more your policy can see (or the more parameters you pass), the more chances the policy has to learn. However, irrelevant observations can cause your policy to overfit. In the same way, lack of information can result in slow learning or no learning at all.

Setting up the right _action_ and _observation_ spaces in order for your policy to learn as fast and as better as possible is part of the reinforcement learning challenge and it will vary depending on each problem.

By default, ALPypeRL assumes that the observation space is going to be an array that can go from `1` to `n-dimension` and wrapped using the **Box** space.

## Wrap your `CustomEnv` around the `AnyLogicEnv`

In order for the `rllib` configuration to accept your environment, you must wrap it around the `AnyLogicEnv` (in python terms, it requires you to **inherit** this class). This environment contains all the required functions that `rllib` is expecting. At the same time, it will handle the connections directly with your AnyLogic model.

Going back to the _CartPole-v0_ example, your _python script_ for training shoul look like:

```python
import math
from gymnasium import spaces
import numpy as np
from alpyperl import AnyLogicEnv


class CartPoleEnv(AnyLogicEnv):

    def __init__(self, env_config=None):

        # Thresholds
        theta_threshold_radians = 12 * 2 * math.pi / 360.0
        x_threshold = 2.4
        # Observation space array thresholds
        high = np.array(
            [
                x_threshold * 2,
                np.finfo(np.float32).max,
                theta_threshold_radians * 2,
                np.finfo(np.float32).max
            ]
        )
        # Action/observation spaces
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)
        
        # Initialise AnyLogic environment experiment
        super(CartPoleEnv, self).__init__(env_config)
```

As you can see, we have created a simple action space with 2 values as `spaces.Discrete(2)` which can take either `0` or `1`. Later in the simulation, you will be in charge of translating these indices into specifict actions. 

On the other hand, we have created an array (size 4) for the observations using the `spaces.Box(min, max)`. The content of the array is expected to be: cartpole position, linear velocity, pole angle against vertical and angular velocity.

When creating a _Box_ space, you will be asked to provide the minimum and maximum values. For this particular problem, the minimum and maximum ranges for the observation space are limited to the cartPole x position and the angle of the pole. The horizontal position represents the limits set in the AnyLogic model (if the car goes beyond the screen) and a certain angle that is considered non-recoverable.

**Another very important step is to call `super(CartPoleEnv, self).__init__(env_config)` at the end of your configuration**. This step will execute the initialization code defined in the parent class `AnyLogicEnv`

## Policy configuration and training execution

Once your environment has been properly wrapped around the `AnyLogicEnv` you are good to continue setting up the policy that you decide to choose to train (e.g. PPO) and start the training process.

There are plenty of [policies available](https://docs.ray.io/en/latest/rllib/rllib-algorithms.html) under the `rllib` package. All of them have their own characteristics and configurable parameters which you'll learn to use. Other settings are common accross algorithms.

In this example we will be using the **PPO** or **Proximal Policy Optimization** algorithm. You can find more details [here](https://docs.ray.io/en/latest/rllib/rllib-algorithms.html#ppo).

An example of training script:


```python
from alpyperl.examples.cartpole_v0.cartpole_env import CartPoleEnv
from ray.rllib.algorithms.ppo import PPOConfig


policy = (
    PPOConfig()
    .rollouts(
        num_rollout_workers=1,
        num_envs_per_worker=1,
    )
    .environment(
        CartPoleEnv, 
        env_config={
            'run_exported_model': False,
            'exported_model_loc': './resources/exported_models/cartpole_v0'
        }
    )
    .build()
)

for _ in range(10):
    result = policy.train()

checkpoint_dir = policy.save("./resources/trained_policies/cartpole_v0")
print(f"Checkpoint saved in directory '{checkpoint_dir}'")

# Close all enviornments
policy.stop()
```

There are a few important notes to take here:

* If you decide to **scale** your training to multiple _workers_ and _environments_, you must be aware that this is only possible if you are in a possession of an AnyLogic license. That will allow you to export the model into standalone executable. Once you do so, you can proceed to increase the `num_rollout_workers` and `num_envs_per_worker` to more than 1 (check this [link](https://docs.ray.io/en/latest/rllib/core-concepts.html) for further details and options). You will also need to set some environment variables via `env_config`. The `run_exported_model` controls whether you want to run an exported model or directly from AnyLogic. The `exported_model_loc` specifies the location of the exported model folder (it will default to `./exported_model`).

* If you are unable to export your model or you are currently debugging it and running it directly from AnyLogic, you should default `num_rollout_workers` and `num_envs_per_worker` to `1` and set `run_exported_model` to `False`. Then, when you run your train script, you should be getting a message informing you that your python script is ready and waiting for your simulation model to be launched on the AnyLogic side. If the connection is succesful, you will see your model running (as fast as possible). That indicates that the training has started. Note that you define the number of _training steps_ in the _for loop_ that encapsulates your `policy.train()`.

## Track your training progress

`rllib` uses **tensorboard** to display and help you analyse many parameters from your current policy training.

![Tensorboard](images/tensorboard.png)

By default, TensorBoard will be saving the training parameters into `~/ray_results`. If you want to launch the dashboard and visualise them, you can execute:
```
tensorboard --logdir=~/ray_results
```

_Note: most likely you will be looking to see your policy **mean reward** as the training progresses. Once your TensorBoard has been launched, you can head to 'SCALARS' and apply a filter to display 'reward'-related parameters (as shown in the screenshot)_.

## The CartPole-v0 implementation

> You may find the source code of the _CartPole-v0_ [here](https://github.com/MarcEscandell/ALPypeRL/tree/main/alpyperl/examples/cartpole_v0/CartPole_v0).

In this section, you can have a more detailed look on how the _CartPole-v0_ has been implemented in AnyLogic. Before that, though, you should have connected your AnyLogic model correctly using the **ALPypeRLConnector** agent. Click [here]() to review how this is done.

Once setup properly, we can continue implementing the required functions by `ALPypeRLClientController` interface (remember that you must implement them!):

* `void takeAction(ActionSpace action)`. This function takes `ALPypeRLConnector.ActionSpace` as an argument. `ActionSpace` class has been build around the assumption that actions can be: a **discrete** value (or _integer_), a **continuous** value or an **array of doubles**. You can access this values by calling `int getIntAction()`, `double getDoubleAction()` or `double[] getActionArray()`. Note that the method that you are calling should be consistent with the **ActionSpace** that you defined in the custom environment that inherited `AnyLogicEnv`. For example, calling `getIntAction` only makes sense if you have defined a `spaces.Discrete(n)`. In case there is a missmatch, an exception will be thrown. 

  Following is the code used for _CartPole-v0_ example in AnyLogic:
  ```java
    // Perform action
    switch (action.getIntAction()) {

        case 0:
            cartPole.applyForce(-1);
            break;
        
        case 1:
            cartPole.applyForce(1);
            break;
    }

    // Check if cartpole has reached max steps
    // or has reached position or angle boundaries.
    boolean exeedPhysLim = cartPole.getXPosition() < -X_THRESHOLD 
                        || cartPole.getXPosition() > X_THRESHOLD 
                        || cartPole.getAngle() < -THETA_THRESHOLD 
                        || cartPole.getAngle() > THETA_THRESHOLD;
    boolean exeedTimeLim = time() == getEngine().getStopTime();

    // Rewards and completion
    if (!exeedPhysLim && !exeedTimeLim) {
        // Set reward
        reward = 1;
    } else {
        // Set reward
        reward = exeedPhysLim ? 0: 1;
        // Finish simulation
        done = true;
    }
  ```

* `double[] getObservation()`. For _CartPole-v0_ example, 4 parameters will be collected and returned in array form:
  * X position.
  * Linear velocity.
  * Pole Angle.
  * Angular velocity.

  The body of the function is pretty straight forward:
  ```java
    return new double[] {
        cartPole.getXPosition(),
        cartPole.getLinearVelocity(),
        cartPole.getAngle(),
        cartPole.getAngularVelocity()
    };
  ```

* `double getReward()`. As you saw in the code above, a reward of **1** is collected for every step of the simulation where the cart and the pole are within the set boundaries. That is why the reward is a local variable that is set when on `takeAction` function.

* `boolean hasFinished()`. Just like `getReward`, there is a local variable `done` that will indicate if the model has exceeded the set boundaries or it has reach the end of the simulation clock. It is set in `takeAction`.

Next, [how to set continuous actions. The CartPole-v1 example](https://github.com/MarcEscandell/alpyperl/wiki/CartPoleV1).
