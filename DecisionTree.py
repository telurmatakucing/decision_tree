import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

st.set_page_config(page_title="Decision Tree Classifier", layout="wide")
st.title("Decision Tree Classifier")

# 1. Load data
data = pd.read_excel('BlaBla.xlsx')
data['UMUR_TAHUN'] = pd.to_numeric(data['UMUR_TAHUN'], errors='coerce')
data = data.dropna()

st.subheader("Data Awal")
st.dataframe(data)

# === INFO DATASET ===
st.subheader("ℹInfo Dataset")
st.write(f"Jumlah baris: **{data.shape[0]}**, Jumlah kolom: **{data.shape[1]}**")
st.write("Tipe data setiap kolom:")
st.write(data.dtypes)

# 2. Pisahkan fitur & target
X = data.drop(columns=['A'])
y = data['A']

# === DISTRIBUSI KELAS ===
st.subheader("Distribusi Kelas Target")
st.bar_chart(y.value_counts())

# 3. Split training & testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Latih Decision Tree (default)
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# 5. Akurasi & classification report di 2 kolom
col1, col2 = st.columns(2)

with col1:
    st.subheader("Akurasi Model")
    akurasi = round(accuracy_score(y_test, clf.predict(X_test)) * 100, 2)
    st.metric("Akurasi", f"{akurasi}%")

with col2:
    st.subheader("Classification Report")
    st.text(classification_report(y_test, clf.predict(X_test)))

# 6. Visualisasi Decision Tree
st.subheader("Visualisasi Decision Tree")
fig = plt.figure(figsize=(20,10))
plot_tree(
    clf,
    filled=True,
    rounded=True,
    feature_names=X.columns,
    class_names=[str(c) for c in clf.classes_]
)
st.pyplot(fig)

# 7. Sidebar: Prediksi Input Baru
st.sidebar.header("Prediksi Input Baru")

input_data = []
for col in X.columns:
    if X[col].dtype == 'int64' or X[col].dtype == 'float64':
        val = st.sidebar.number_input(
            f"{col}",
            min_value=int(X[col].min()),
            max_value=int(X[col].max()),
            value=int(X[col].median())
        )
    else:
        val = st.sidebar.selectbox(f"{col}", options=X[col].unique())
    input_data.append(val)

if st.sidebar.button("Prediksi"):
    pred = clf.predict([input_data])[0]
    st.sidebar.success(f"Hasil Prediksi: {pred}")
