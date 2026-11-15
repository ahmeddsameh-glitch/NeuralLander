import numpy as np

class Neuron :
    def __init__(self,num_inputs = 2):
        self.weights = np.random.randn(num_inputs)
        self.inputs = []
        self.bias = np.random.randn()
        self.output = 0
        self.error = 0
        self.my_lambda = 0.5
        self.eta = 0.05 # Learning rate
        self.alpha = 0.5 # momentum
        self.current_delta = 0
        # last weights of previous change
        self.previous_weight_changes = [0.0] * num_inputs
        self.previous_bias_change = 0
    def sigmoid_function(self):
        return 1 / ( 1 + 2.72 ** (-self.my_lambda * self.output) )
    def feed_forward_path(self,inputs):
        self.output = 0
        self.inputs = inputs
        for i,input in enumerate(inputs):
            self.output += input * self.weights[i]
        self.output += self.bias
        self.output = self.sigmoid_function()
        return self.output
    def back_propagation(self):
        self.update_weight()
        self.update_bias()
    def update_weight(self):
        for i in range(len(self.weights)):
            change_in_weight = self.eta * self.current_delta * self.inputs[i] + self.alpha * self.previous_weight_changes[i]
            self.weights[i] += change_in_weight
            self.previous_weight_changes[i] = change_in_weight
    def update_bias(self):
        change_in_bias = self.eta * self.current_delta * 1 + self.alpha * self.previous_bias_change
        self.bias += change_in_bias
        self.previous_bias_change = change_in_bias
    def error_calculation_output_layer(self,target):
        self.error = target - self.output
        self.gradient_calculation()
    # old weights not new ones
    def error_calculation_hidden_layer(self,next_layer_deltas,next_layer_weights):
        self.error = 0 
        for delta , weight in zip(next_layer_deltas,next_layer_weights):
            self.error += delta * weight 
        self.gradient_calculation()
    def gradient_calculation(self):
        self.current_delta =  self.my_lambda * self.error * self.output * ( 1 - self.output)

