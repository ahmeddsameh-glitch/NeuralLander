import matplotlib.pyplot as plt
from DataClean import CleanData
from Neural_Network import NeuralNetwork


class NeuralNetHolder:

    def __init__(self, weights_file="model_weights.csv"):
        super().__init__()
        self.weights_file = weights_file
        self.network = NeuralNetwork(num_of_hidden_neurons=6)
        self.cleaner = CleanData()
        try:
            # if weights already exists , load it
            self.load_weights()
            print(f"Loaded saved weights : {self.weights_file}")
        except FileNotFoundError:
            self.cleaner.split_lines()
            self.train_network(epochs=200)

    def train_network(self, epochs=200):
        train_losses = []
        val_losses = []
        best_val_loss = float("inf")
        for epoch in range(epochs):
            # Shuffle training data every epoch to prevent momentum cycles
            self.cleaner.shuffle_list(self.cleaner.train_data)
            # 1. Training pass (forward + backprop)
            train_loss = 0.0
            for row in self.cleaner.train_data:
                inputs = [row[0], row[1]]   # [X_dist, Y_dist]
                targets = [row[2], row[3]]  # [Vel_Y, Vel_X]
                preds = self.network.forward_path(inputs)
                self.network.back_propogation(targets)
                train_loss += ((targets[0] - preds[0]) ** 2 + (targets[1] - preds[1]) ** 2) / 2.0
            avg_train_loss = train_loss / len(self.cleaner.train_data) if len(self.cleaner.train_data) > 0 else 0.0
            avg_train_rmse = avg_train_loss ** 0.5
            train_losses.append(avg_train_loss)
            # 2. Validation pass (forward only)
            val_loss = 0.0
            for row in self.cleaner.val_data:
                inputs = [row[0], row[1]]
                targets = [row[2], row[3]]
                preds = self.network.forward_path(inputs)
                val_loss += ((targets[0] - preds[0]) ** 2 + (targets[1] - preds[1]) ** 2) / 2.0
            avg_val_loss = val_loss / len(self.cleaner.val_data) if len(self.cleaner.val_data) > 0 else 0.0
            avg_val_rmse = avg_val_loss ** 0.5
            val_losses.append(avg_val_loss)
            print(
                f"Epoch {epoch + 1}/{epochs} - "
                f"Train Loss (MSE): {avg_train_loss:.6f} - "
                f"Val Loss (MSE): {avg_val_loss:.6f} - "
                f"Train RMSE: {avg_train_rmse:.6f} - "
                f"Val RMSE: {avg_val_rmse:.6f}"
            )
            # 3. Save weights whenever validation loss improves
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                self.save_weights()
        # 4. Reload the best weights before finishing and plotting
        self.load_weights()
        self.plot_loss_graph(train_losses, val_losses)

    def save_weights(self):
        # Row 0: mins | Row 1: maxs | Remaining rows: each neuron's weights + bias
        lines = [
            ",".join(str(float(x)) for x in self.cleaner.mins),
            ",".join(str(float(x)) for x in self.cleaner.maxs),
        ]
        all_neurons = self.network.hidden_layer.neurons + self.network.output_layer.neurons
        for neuron in all_neurons :
            row_vals = [str(float(w)) for w in neuron.weights] + [str(float(neuron.bias))]
            lines.append(",".join(row_vals))
        with open(self.weights_file, "w") as f:
            f.write("\n".join(lines))

    def load_weights(self):
        with open(self.weights_file, "r") as f:
                    raw_lines = [line.strip() for line in f.read().split("\n") if line.strip()]

        self.cleaner.mins = [float(x) for x in raw_lines[0].split(",")]
        self.cleaner.maxs = [float(x) for x in raw_lines[1].split(",")]

        all_neurons = self.network.hidden_layer.neurons + self.network.output_layer.neurons
        for i, neuron in enumerate(all_neurons):
            parts = [float(x) for x in raw_lines[2 + i].split(",")]
            neuron.weights = parts[:-1]
            neuron.bias = parts[-1]

    def plot_loss_graph(self, train_losses, val_losses):
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(train_losses) + 1), train_losses, label="Training Loss (MSE)")
        plt.plot(range(1, len(val_losses) + 1), val_losses, label="Validation Loss (MSE)")
        plt.xlabel("Epochs")
        plt.ylabel("Mean Squared Error (MSE)")
        plt.title("Training vs. Validation Loss Across Epochs")
        plt.legend()
        plt.grid(True)
        plt.savefig("loss_graph.png")
        plt.show()
    def predict(self, input_row):
        # Parse input_row from game ("X_dist,Y_dist")
        if isinstance(input_row, str):
            parts = input_row.strip().split(",")
            raw_x = float(parts[0])
            raw_y = float(parts[1])
        else:
            raw_x = float(input_row[0])
            raw_y = float(input_row[1])

        # 1. Normalize live inputs(col 0 = X_dist , col 1 = Y_dist)
        norm_x = self.cleaner.normalize_value(raw_x, 0, clip=True)
        norm_y = self.cleaner.normalize_value(raw_y, 1, clip=True)

        # 2. Forward pass through neural network -> outputs [norm_vel_y, norm_vel_x]
        norm_vel_y, norm_vel_x = self.network.forward_path([norm_x, norm_y])

        # 3. Denormalize outputs using CleanData.denormalize (col 2 = Vel_Y, col 3 = Vel_X)
        real_vel_y = self.cleaner.denormalize(norm_vel_y, 2)
        real_vel_x = self.cleaner.denormalize(norm_vel_x, 3)

        return [real_vel_x, real_vel_y]

if __name__ == "__main__":
    holder = NeuralNetHolder()