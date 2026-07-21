import numpy as np
import pandas as pd


def load_data(train_path="data/train.csv", test_path="data/test.csv", dev_size=1000):
    data_train = pd.read_csv(train_path)
    data_test = pd.read_csv(test_path)

    data_train = np.array(data_train)
    m, n = data_train.shape
    np.random.shuffle(data_train)

    data_dev = data_train[0:dev_size].T
    y_dev = data_dev[0]
    x_dev = data_dev[1:n] / 255.0

    data_train = data_train[dev_size:m].T
    y_train = data_train[0]
    x_train = data_train[1:n] / 255.0

    return x_train, y_train, x_dev, y_dev, data_test
