import pennylane as qml
import numpy as np

N_QUBITS = 4
N_LAYERS = 2

dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev)
def quantum_circuit(inputs, weights):

    for i in range(N_QUBITS):
        qml.RY(inputs[i], wires=i)

    qml.templates.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))

    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


class SimpleQNN:
    def __init__(self, num_classes=4):
        self.num_classes = num_classes
        self.weights = np.random.randn(N_LAYERS, N_QUBITS, 3)

    def predict(self, X):
        outputs = []
        for x in X:
            q_out = quantum_circuit(x[:N_QUBITS], self.weights)
            probs = self._softmax(np.array(q_out))
            outputs.append(probs)
        return np.array(outputs)

    def _softmax(self, x):
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum()

    def save(self, path):
        np.save(path, self.weights)

    def load(self, path):
        self.weights = np.load(path)