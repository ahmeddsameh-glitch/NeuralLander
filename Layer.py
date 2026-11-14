from Neuron import Neuron
class Layer:
    def __init__(self,num_of_neurons,num_inputs):
        self.neurons = []
        self.num_of_neurons = num_of_neurons
        self.num_inputs = num_inputs
        self.create_neurons()
    def create_neurons(self):
        for i in range(self.num_of_neurons):
            neuron = Neuron(self.num_inputs)
            self.neurons.append(neuron)
        return self.neurons 
    def feed_forward_layer(self,inputs):
        outputs = []
        for i in range(len(self.neurons)):
            output = self.neurons[i].feed_forward_path(inputs)
            outputs.append(output)
        return outputs
    def error_output_layer(self,targets):
        for i in range(len(self.neurons)):
            # compare each neuron output with the real target
            self.neurons[i].error_calculation_output_layer(targets[i])
    def error_hidden_layer(self,next_layer):
        # calculate all deltas from the next layer
        next_layer_deltas = []
        for next_neuron in next_layer.neurons:
            next_layer_deltas.append(next_neuron.current_delta)
        # for each hidden neuron i grab weights[i] from every neuron in the next layer
        for i in range(len(self.neurons)):
            next_layer_weights = []
            for next_neuron in next_layer.neurons:
                next_layer_weights.append(next_neuron.weights[i])
            self.neurons[i].error_calculation_hidden_layer(next_layer_deltas, next_layer_weights)
    def backward_propagation_layer(self):
        for i in range(len(self.neurons)):
            self.neurons[i].back_propagation()