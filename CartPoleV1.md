# How to set continuous actions. The CartPole-v1 example

> You may find the source code of the _CartPole-v1_ [here](https://github.com/MarcEscandell/ALPypeRL/tree/main/alpyperl/examples/cartpole_v1/CartPole_v1).

The _CartPole-v1_ model is extremelly similar to _v0_. However, this time, instead of only allowing two 2 actions (`0` or `1`, representing _right_ or _left_) you are going to define a single range of values that goes from anywere between `-1` and `1`. Such change will impact the orginal model in the following parts:

* **Observation space**. Now the `spaces.Discrete(2)` instance is no longer valid. To create a continuous range, you have to use `spaces.Box`. So you will be replacing your `self.action_space` in your `CartPoleEnv(AnyLogicEnv)` to:
  ```python
  self.action_space = spaces.Box(-1, 1, dtype=np.float32)
  ```

* `takeAction(ActionSpace Action)` function implementation in AnyLogic. You will now be changing the first part of the body to:
  ```java
    // Perform action
    cartPole.applyForce(action.getDoubleAction());

    // [...]
  ```

Everything else remains untouched.

Next, [how to set an array of continuous actions. The CarPole-v2 example](https://github.com/MarcEscandell/alpyperl/wiki/CartPoleV2).