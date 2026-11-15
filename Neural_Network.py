from Layer import Layer
class NeuralNetwork :
    def __init__(self,num_of_hidden_neurons):
        self.num_of_input_neurons = 2
        self.num_of_hidden_neurons = num_of_hidden_neurons
        self.num_of_output_neurons = 2
        self.hidden_layer = Layer(self.num_of_hidden_neurons,self.num_of_input_neurons)
        self.output_layer = Layer(self.num_of_output_neurons,self.num_of_hidden_neurons)
    def forward_path(self,inputs):
        out_hidden_layer = self.hidden_layer.feed_forward_layer(inputs)
        out_output_layer = self.output_layer.feed_forward_layer(out_hidden_layer)
        return out_output_layer
    def back_propogation(self,targets):
        # should update the errors and deltas of the layers first then update the weights so the error be calculated 3la elold weights
        self.output_layer.error_output_layer(targets)
        self.hidden_layer.error_hidden_layer(self.output_layer)
        self.output_layer.backward_propagation_layer()
        self.hidden_layer.backward_propagation_layer()
