# The AnyLogic Connector

In this page you will learn how to setup your connection from the AnyLogic side. To make the explanation more straightforward, we will be using the [CartPole-v0]([CartPole-V0.md](https://github.com/MarcEscandell/alpyperl/wiki/CartPoleV1)) example.

> You may find the source code of the _CartPole-v0_ [here](https://github.com/MarcEscandell/ALPypeRL/tree/main/alpyperl/examples/cartpole_v0/CartPole_v0).

The summary of steps required to follow are:

1. Add **ALPypeRL Connector Library** to your _AnyLogic Palette_.
2. Drag and drop an instance of **ALPypeConnector** to your **root** (also defaulted as `Main` the first time you create a model).
3. Add **ALPypeRLClientController** interface to the list of interfaces in your **root** agent and **implement** the required functions.
4. Call `requestAction` when the RL agent in the simulation requires a new action (or a new instruction) to continue with the run.

## Add ALPypeRLConnector library to your AnyLogic Palette

The first thing that you must do is to add the [ALPypeRL Connector Library](https://github.com/MarcEscandell/ALPypeRL/tree/main/bin) to your AnyLogic _Palette_.

If you are not familiar with AnyLogic, this is a pretty straight forward step. You just need to look for the green cross at the end of the _Palette_ screen (the location of the _Palette_ might vary based on your AnyLogic view arrangement. In general, the _Palette_ is presented together with the _Projects_ structure and on the left hand side. So you just need to go to the left down corner).

![Add new library to AnyLogic Palette](images/add_new_library_anylogic_palette.png)

Once you find it, just click and select `Manage Libraries...`. Then click the `Add` button and select the [ALPypeRLLibrary.jar](https://github.com/MarcEscandell/ALPypeRL/tree/main/bin) file.

![Add new library to AnyLogic Window](images/add_new_library_anylogic_window.png)

You should now be able to see the newely added library in your list of available libraries at the _Palette_.

![ALPypeRL library in Palette](images/alpyperlconnector_library.png)

## Drag and drop an instance of ALPypeRLConnector

Now that you have access to the **ALPypeRL Connector** from AnyLogic, you can proceed to drag and drop and instance of it into your model.

Here it is very important that you place the connector in your **root** agent. If you are not familiar with AnyLogic, the root agent is the one that normally holds and compiles the rest of the objects in your simulation (it's like the _home_ for everything else).

_Another reference that you can take_: it's the agent that you select when you set up your `Simulation` experiment as the _Top-level agent_. See the image below:

![AnyLogic root agent](images/root_agent.png)

## Implement `ALPypeRLClientController`

This is a very important step in order for the _ALPypeRL Connector_ to understand what it needs to do when the training starts or when you are evaluating your policy.

First, you must add `ALPypeRLClientConnector` to the list of interfaces of your **root** agent. If you are not familiar with AnyLogic, you can find it by: first click on a random point in the canvas of your root agent (also known as `Main`) and then navigate to the _Properties_ page. Once you are there, you must scroll down and find the section _Advanced Java_. In there, you should be able to see _Implements (comma-separated list of interfaces)_. Then you can add `ALPypeRLClientController`.

![Root interface](images/root_interface.png)

Next, if you try to compile your model, you will be getting at least 4 new errors as shown in the image:

![Interface error](images/interface_errors.png)

This is basically telling you that, if you plan to implement that class, you must implement those functions (it's kind of a contract that you have decided to sign).

You can now drag and drop 4 new functions. Their arguments and return types must be as follows (otherwise the compilation error won't go away):

* `void takeAction(ActionSpace action)`: Here you must tell the model what to do or how to apply the action that is comming as an argument. _Note that the action type must match what you have (or will define) in your python script. Refer to [Gym Action and Observation spaces](https://github.com/MarcEscandell/alpyperl/wiki/CartPoleV1)._

* `double[] getObservation()`: Return the observation seen at that moment in time in the form of a `double[]` array.

* `double getReward()`: Return the reward observed at that moment in time. _Note that this should not be a cumulated value_ (e.g. in the [CartPole-v0](CartPole-V0.md) example, the cart gets a reward of 1 for every step that manages to keep the pole straight and within boundaries).

* `boolean hasFinised()`: Return `true` if any custom rule that required the simulation to stop has been met (e.g. the pole attached to the cart has exceeded a certain non-recoverable angle or the simulation has reached the end).

![Interface implementation](images/interface_impl.png)

## Call `requestAction` when the RL agent in the simulation requires a new action

In this last step, you simply must **call `requestAction()` at the location where your agent will need to receive an action** so it can proceed.

The function is accessible from the `alPypeRLConnector` instance (e.g. `alPypeRLConnector.requestAction()`).

In the [CartPole-v0](CartPole-V0.md) example, there is a cyclic event that updates the status of the system (_horizontal positon_, _cart speed_, _pole angle_ and _pole angular velocity_). At that moment in the simulation, the cartpole is requesting the next action: whether to apply a force on the right or the left.

![requestAction() function](images/event_request_action.png)

Next, [how to train your first policy. Action and Observation spaces and the CartPole-v0 example](https://github.com/MarcEscandell/alpyperl/wiki/CartPoleV0)