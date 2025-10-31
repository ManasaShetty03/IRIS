import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn import metrics

# Load dataset
iris = pd.read_csv("Iris.csv")   # keep Iris.csv in same folder
iris = iris.drop(["Id"], axis=1)

# Features and target
X = iris.drop(["Species"], axis=1)
Y = iris["Species"]

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.3, random_state=1)

# Train KNN model
knnc = KNeighborsClassifier(n_neighbors=3)
knnc.fit(x_train, y_train)

# Streamlit UI
st.title("🌸 Iris Flower Species Prediction")

# Split screen into two halves
col1, col2 = st.columns(2)

# ---------------- LEFT SIDE = INPUT ----------------
with col1:
    st.header("🔹 Input Measurements")
    sepal_length = st.number_input("Sepal Length (cm)", min_value=1.0, max_value=10.0, step=0.1)
    sepal_width = st.number_input("Sepal Width (cm)", min_value=1.0, max_value=10.0, step=0.1)
    petal_length = st.number_input("Petal Length (cm)", min_value=1.0, max_value=10.0, step=0.1)
    petal_width = st.number_input("Petal Width (cm)", min_value=1.0, max_value=10.0, step=0.1)
    predict_btn = st.button("🔍 Predict Species")

# ---------------- RIGHT SIDE = OUTPUT ----------------
with col2:
    st.header("🔹 Prediction Result")
    if predict_btn:
        input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        prediction = knnc.predict(input_data)
        species = prediction[0]

        st.success(f"🌼 Predicted Species: **{species}**")

        # Show corresponding image
        if species == "Iris-setosa":
            st.image("iris-setosa.jpeg", caption="Iris-setosa", use_container_width=True)
        elif species == "Iris-versicolor":
            st.image("Iris_versicolor.jpg", caption="Iris-versicolor", use_container_width=True)
        elif species == "Iris-virginica":
            st.image("iris_virginica.jpg", caption="Iris-virginica", use_container_width=True)

        # Show model accuracy
        accuracy = metrics.accuracy_score(y_test, knnc.predict(x_test))
        st.info(f"🔎 Model Accuracy: {accuracy:.2f}")
