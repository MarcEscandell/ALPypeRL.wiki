# How to set an array of continuous actions. The CarPole-v2 example.

> You may find the source code of the _CartPole-v2_ [here](https://github.com/MarcEscandell/ALPypeRL/tree/main/alpyperl/examples/cartpole_v2/CartPole_v2).

_CartPole-v2_ example is a continuation of _v1_. In this case, your action space will be defined as an array of size 2 (which you can grow to any `n` size to suit your specific problem). The value of the indices refer to whether the force is applied from _left_ (index `0`) or _right_ (index `1`) and the intensity of each.

You will have to modify exactly the same pieces of the model as you did for _v1_, resulting in:

* A new **action space** as shown in the code below:
  ```python
  self.action_space = spaces.Box(np.array([0, -1]), np.array([1, 0]), dtype=np.float32)
  ```
* And a new first part of the `takeAction(ActionSpace action)` function body:
  ```java
    // Perform action
    double[] actionArray = action.getActionArray();
    cartPole.applyForce(actionArray[1] + actionArray[0]);

    // [...]
  ```

  Next, [scaling your training](https://github.com/MarcEscandell/alpyperl/wiki/ScaleTraining)