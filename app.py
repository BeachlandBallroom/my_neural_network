from pathlib import Path
from PIL import Image
import streamlit as st

from nn.training import train
from nn.data import load_data
from nn.evaluation import get_accuracy, make_predictions, test_prediction
from nn.config import EPOCHS, ALPHA, OPTIMIZER

st.set_page_config(page_title="Neural network for MNIST dataset", layout="wide")

left_column, right_column = st.columns(2)
with left_column:
    st.subheader("training parameters")
    st.metric("Epochs", f"{EPOCHS}")
    st.metric("Alpha", f"{ALPHA}")
    st.metric("Optimizer", OPTIMIZER)

if 'clicked' not in st.session_state:
    st.session_state.clicked = False

def click_button():
    st.session_state.clicked = True

st.button('Click me', on_click=click_button)

dev_accuracy = 0

if st.session_state.clicked:
    with right_column:
    # The message and nested widget will remain on the page
        x_train, y_train, x_dev, y_dev, _ = load_data()
                
        w1, b1, w2, b2 = train(
            x_train,
            y_train,
            EPOCHS,
            ALPHA,
            OPTIMIZER,
        )

        dev_predictions = make_predictions(x_dev, w1, b1, w2, b2)
        dev_accuracy = get_accuracy(dev_predictions, y_dev)

st.subheader(f"Result:")
st.metric("Models confidence: ", f"{dev_accuracy:.1%}")

