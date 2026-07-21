import matplotlib.pyplot as plt
import numpy as np

from nn.model import forward_prop


def get_predictions(a2):
    return np.argmax(a2, 0)


def get_accuracy(predictions, y):
    return np.sum(predictions == y) / y.size


def make_predictions(x, w1, b1, w2, b2):
    _, _, _, a2 = forward_prop(w1, b1, w2, b2, x)
    return get_predictions(a2)


def test_prediction(index, x, y, w1, b1, w2, b2):
    current_image = x[:, index, None]
    prediction = make_predictions(x[:, index, None], w1, b1, w2, b2)
    label = y[index]
    print("Prediction: ", prediction)
    print("Label: ", label)

    current_image = current_image.reshape((28, 28)) * 255
    plt.gray()
    plt.imshow(current_image, interpolation="nearest")
    plt.show()
