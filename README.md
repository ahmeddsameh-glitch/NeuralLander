# Neural Lander

A multi-layer perceptron, written from scratch in Python, that learns to fly and land a lunar lander.

The network takes the lander's distance to the landing pad (X and Y) and predicts the velocity it should have (Vel_X and Vel_Y). Every frame, the game compares that prediction with the lander's real velocity and fires the thrusters to match it.

Made for the CE889 Neural Networks and Deep Learning assignment. The game itself (pygame window, physics, menus) is the baseline provided for the module; the neural network, data processing, training and tuning are my own work.

## Results

| | Value |
| --- | --- |
| Architecture | 2 inputs → 6 hidden → 2 outputs |
| λ (sigmoid slope) | 1.5 |
| η (learning rate) | 0.3 |
| α (momentum) | 0.7 |
| Training RMSE | 0.1200 |
| Validation RMSE | 0.1206 |
| Test RMSE | 0.1201 |
| Baseline (always predict the average) | 0.1563 |

RMSE is on the normalised 0–1 scale. The network's error is about 23% lower than the baseline, and the three RMSE values are almost the same, so it does not overfit. In the game, the lander reaches the pad and lands.

![Training vs validation loss](loss_graph.png)

## How it works

### 1. Data (`DataClean.py`)

- 322,031 rows collected by playing the game in data-collection mode: `X_dist, Y_dist, Vel_Y, Vel_X`.
- Rows with missing, non-numeric or infinite values, and duplicate rows, are removed.
- Shuffled and split **70% training / 15% validation / 15% test** with a fixed seed (42).
- Min-max normalisation to 0–1. The min and max come **from the training set only**, then are applied to all three sets. Values outside that range are clipped.

This is the only file that uses external libraries (pandas and scikit-learn).

### 2. Network (`Neuron.py`, `Layer.py`, `Neural_Network.py`)

The network is built from three small classes:

| Class | Job |
| --- | --- |
| `Neuron` | Holds its weights and bias. Computes the weighted sum, the sigmoid, its delta and its weight update. |
| `Layer` | A list of neurons. Runs feed forward for the whole layer and passes errors back. |
| `NeuralNetwork` | Connects the hidden layer to the output layer. Runs a forward pass and a backpropagation step. |

- **Feed forward:** `v = Σ wᵢxᵢ + b`, then `y = 1 / (1 + e^(−λv))`
- **Output delta:** `δ = λ · e · y(1 − y)`, where `e = target − output`
- **Hidden delta:** `δ = λ · y(1 − y) · Σ δₖwₖ`, using the output weights from before the update
- **Weight update with momentum:** `Δw(t) = η · δ · x + α · Δw(t−1)`

Weights are updated after every row (online learning).

### 3. Training (`NeuralNetHolder.py`)

- Up to 200 epochs. The training data is shuffled before each epoch.
- After every epoch the validation MSE is checked. Whenever it is the best so far, the weights are saved.
- At the end, the best weights are loaded back, so the game always uses the epoch with the lowest validation error.
- `model_weights.csv` stores the normalisation mins and maxs together with all weights and biases, so the game can start without retraining.

### 4. Hyperparameter tuning (`HyperparameterTuning.py`)

Tuning is done in Python instead of MATLAB, on my own network classes. Two methods are compared on the same data sample (30,000 training rows, 10,000 validation rows):

- **One at a time:** tune hidden neurons, then λ, then η, then α, keeping the best value each time (20 runs).
- **Grid search:** try every combination of a smaller set of values (81 runs).

The winner of each method is retrained on the full training set and checked on the test set. Both methods chose 6 hidden neurons and λ = 1.5; grid search gave the slightly better result.

![Tuning results](tuning_rmse.png)

### 5. Playing the game

When the game starts, `NeuralNetHolder` loads `model_weights.csv`, or trains a new network if the file is missing. Each frame, `predict()`:

1. normalises the live X and Y distances with the saved training mins and maxs,
2. runs a forward pass,
3. converts the outputs back to real velocities,
4. returns `[Vel_X, Vel_Y]` to the game.

## Running it

Requires Python 3.

```bash
pip install pygame numpy pandas scikit-learn matplotlib
python Main.py
```

To retrain the network, delete `model_weights.csv` and start the game again. Training needs the dataset `ce889_dataCollection.csv` in the project folder.

To run the tuning:

```bash
python HyperparameterTuning.py
```

## Project structure

| File | Description |
| --- | --- |
| `Neuron.py` | Single neuron: sigmoid, delta, weight update with momentum |
| `Layer.py` | Layer of neurons |
| `Neural_Network.py` | 2-6-2 network: forward pass and backpropagation |
| `DataClean.py` | Cleaning, splitting and normalising the data |
| `NeuralNetHolder.py` | Training, validation, saving/loading weights, predictions for the game |
| `HyperparameterTuning.py` | One-at-a-time and grid-search tuning |
| `Main.py`, `GameLoop.py`, … | The lander game (module baseline) |
