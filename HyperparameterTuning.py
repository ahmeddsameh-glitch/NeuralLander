import itertools
import random
import matplotlib.pyplot as plt
from DataClean import CleanData
from Neural_Network import NeuralNetwork

EPOCHS = 15

# method 1 values, tuned one by one in this order
search_space = {
    "hidden": [4, 6, 8, 10, 12],
    "lambda": [0.3, 0.5, 0.8, 1.0, 1.5],
    "eta":    [0.01, 0.05, 0.1, 0.3, 0.5],
    "alpha":  [0.0, 0.3, 0.5, 0.7, 0.9],
}
# method 2 values, smaller lists because every combination is tried (3^4 = 81 runs)
grid_space = {
    "hidden": [4, 6, 8],
    "lambda": [0.5, 1.0, 1.5],
    "eta":    [0.05, 0.1, 0.3],
    "alpha":  [0.3, 0.5, 0.7],
}


def get_rmse(network, data):
    error = 0.0
    for row in data:
        preds = network.forward_path([row[0], row[1]])
        error += ((row[2] - preds[0]) ** 2 + (row[3] - preds[1]) ** 2) / 2.0
    return (error / len(data)) ** 0.5


def train_and_score(params, train_data, val_data):
    random.seed(42)  # same starting weights each run so the comparison is fair
    network = NeuralNetwork(num_of_hidden_neurons=params["hidden"])
    for neuron in network.hidden_layer.neurons + network.output_layer.neurons:
        neuron.my_lambda = params["lambda"]
        neuron.eta = params["eta"]
        neuron.alpha = params["alpha"]
        neuron.weights = [random.gauss(0, 1) for _ in neuron.weights]
        neuron.bias = random.gauss(0, 1)
    data = list(train_data)
    best_val = float("inf")
    for epoch in range(EPOCHS):
        random.shuffle(data)
        for row in data:
            network.forward_path([row[0], row[1]])
            network.back_propogation([row[2], row[3]])
        best_val = min(best_val, get_rmse(network, val_data))
    print(params, "val RMSE:", round(best_val, 5))
    return best_val, network


def one_at_a_time(train_data, val_data):
    best = {"hidden": 6, "lambda": 0.5, "eta": 0.05, "alpha": 0.5}
    scores = {}
    for name, values in search_space.items():
        scores[name] = [train_and_score(dict(best, **{name: v}), train_data, val_data)[0] for v in values]
        best[name] = values[scores[name].index(min(scores[name]))]
        print("best", name, "=", best[name])
    return best, scores


def grid_search(train_data, val_data):
    best, best_score = None, float("inf")
    for values in itertools.product(*grid_space.values()):
        params = dict(zip(grid_space.keys(), values))
        score, _ = train_and_score(params, train_data, val_data)
        if score < best_score:
            best, best_score = params, score
    return best


if __name__ == "__main__":
    cleaner = CleanData()
    train_data, val_data, test_data = cleaner.split_lines()
    # tune on a smaller sample so it doesnt take forever
    random.seed(42)
    tune_train = random.sample(train_data, min(30000, len(train_data)))
    tune_val = random.sample(val_data, min(10000, len(val_data)))

    best_one, scores = one_at_a_time(tune_train, tune_val)
    best_grid = grid_search(tune_train, tune_val)

    # train both winners on the full data and check on the test set
    for name, params in [("one at a time", best_one), ("grid search", best_grid)]:
        val_score, network = train_and_score(params, train_data, val_data)
        print(name, params, "val RMSE:", round(val_score, 5), "test RMSE:", round(get_rmse(network, test_data), 5))

    # validation RMSE for each value tried in method 1
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, name in zip(axes.flat, search_space):
        ax.plot([str(v) for v in search_space[name]], scores[name], marker="o")
        ax.set_title(name + " (best = " + str(best_one[name]) + ")")
        ax.set_ylabel("val RMSE")
        ax.grid(True)
    fig.tight_layout()
    fig.savefig("tuning_rmse.png")
    plt.show()
