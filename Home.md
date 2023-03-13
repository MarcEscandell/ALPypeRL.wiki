Welcome to the **ALPypeRL** wiki!

**ALPypeRL** or _AnyLogic Python Pipe for Reinforcement Learning_ is an open source library that will allow you to create and run RL experiments using simulations build in the AnyLogic software. With this package, the user can dedicate their time to what it matters: building the right playground (AnyLogic simulation) for the RL policy to learn appropriately.

You can find more details on how ALPypeRL works by clicking the links below:

0. [Reinforcement Learning basics (optional)](https://github.com/MarcEscandell/alpyperl/wiki/RLBasics).
1. [How to setup the AnyLogic Connector](https://github.com/MarcEscandell/alpyperl/wiki/AnyLogicConnector).
2. [How to train your first policy. Action and Observation spaces and the CartPole-v0 example](https://github.com/MarcEscandell/alpyperl/wiki/CartPoleV0).
3. [How to set continuous actions. The CartPole-v1 example](https://github.com/MarcEscandell/alpyperl/wiki/CartPoleV1).
4. [How to set an array of continuous actions. The CarPole-v2 example](https://github.com/MarcEscandell/alpyperl/wiki/CartPoleV2).
5. [Scaling your training](https://github.com/MarcEscandell/alpyperl/wiki/ScaleTraining).
6. [Evaluate your trained policy](https://github.com/MarcEscandell/alpyperl/wiki/Evaluation).
7. [Most common issues and how to troubleshoot them](https://github.com/MarcEscandell/alpyperl/wiki/CommonIssues).

## General architecture

The ALPypeRL library consists of 2 artifacts:

* The **ALPypeRL Connector** or **ENVIRONMENT**. If you are familiar with the AnyLogic terms, this object has been basically built from a base _Agent_. It is in charge of creating a connection from the **java** side.
  
* The python **alpyperl** package or **POLICY**. This library will create the connection from the **python** side. Also, you will find other capabilities such as policy deployment.

Here there's an overall diagram to how ALPypeRL connection is built:

![ALPypeRL diagram](images/alpyperl_diagram.jpg)

Proceed to the next steps to get a more detailed view of ALPypeRL.
