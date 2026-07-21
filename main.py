from nn.data import load_data
from nn.training import train
from nn.evaluation import get_accuracy, make_predictions, test_prediction


def main():
    x_train, y_train, x_dev, y_dev, _ = load_data()

    w1, b1, w2, b2 = train(
        x_train,
        y_train,
        iterations=2000,
        alpha=0.001,
        optimizer="adam",
    )

    for i in range(4):
        test_prediction(i, x_train, y_train, w1, b1, w2, b2)

    dev_predictions = make_predictions(x_dev, w1, b1, w2, b2)
    dev_accuracy = get_accuracy(dev_predictions, y_dev)
    print(f"Dev accuracy: {dev_accuracy:.4f}")


if __name__ == "__main__":
    main()
