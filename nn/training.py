import matplotlib.pyplot as plt

from nn.model import init_params, forward_prop, back_prop
from nn.optimizers import update_params_sgd, Adam
from nn.evaluation import get_predictions, get_accuracy


def train(x, y, iterations, alpha, optimizer="adam", beta1=0.9, beta2=0.999, epsilon=1e-8, plot=True):
    history_ac = []
    w1, b1, w2, b2 = init_params()
    adam = Adam(beta1=beta1, beta2=beta2, epsilon=epsilon) if optimizer == "adam" else None

    for i in range(iterations):
        z1, a1, z2, a2 = forward_prop(w1, b1, w2, b2, x)
        dw1, db1, dw2, db2 = back_prop(z1, a1, z2, a2, w2, x, y)

        if optimizer == "adam":
            w1, b1, w2, b2 = adam.step(
                {"w1": w1, "b1": b1, "w2": w2, "b2": b2},
                {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2},
                alpha,
            )
        else:
            w1, b1, w2, b2 = update_params_sgd(w1, b1, w2, b2, dw1, db1, dw2, db2, alpha)

        predictions = get_predictions(a2)
        accuracy = get_accuracy(predictions, y)
        history_ac.append(accuracy)

        if i % 100 == 0:
            print(f"Iteration: {i} | Accuracy: {accuracy:.4f}")

    if plot:
        plt.plot(history_ac)
        plt.xlabel("Iteration")
        plt.ylabel("Accuracy")
        plt.title(f"Training Accuracy ({optimizer.upper()})")
        plt.show()

    return w1, b1, w2, b2
