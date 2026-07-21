import numpy as np


def relu(z):
    return np.maximum(0, z)


def softmax(z):
    return np.exp(z) / sum(np.exp(z))


def deriv_relu(z):
    return z > 0
