import streamlit as st
import numpy as np
from PIL import Image

st.title("برنامه فشرده‌سازی تصویر با SVD")


uploaded_file = st.file_uploader("لطفاً یک تصویر انتخاب کنید", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:


    img = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(img)

    h, w, _ = img_array.shape
    max_k = min(h, w)

    st.subheader("تنظیمات")
    mode = st.radio("روش تعیین فشرده‌سازی:", ["تعداد کامپوننت", "درصد فشرده‌سازی"])

    if mode == "تعداد کامپوننت":
        k = st.slider("تعداد کامپوننت (k):", 1, max_k, max(1, int(max_k * 0.1)))
    else:
        percentage = st.slider("درصد فشرده‌سازی:", 1, 99, 80)
        k = max(1, int(max_k * (1 - percentage / 100)))


    compressed = np.zeros_like(img_array, dtype=float)
    for i in range(3):
        U, S, Vt = np.linalg.svd(img_array[:, :, i], full_matrices=False)
        compressed[:, :, i] = np.dot(U[:, :k], np.dot(np.diag(S[:k]), Vt[:k, :]))

    compressed_final = np.clip(compressed, 0, 255).astype(np.uint8)

    col1, col2 = st.columns(2)
    with col1:
        st.write("تصویر اصلی:")
        st.image(img_array)
    with col2:
        st.write("تصویر فشرده‌شده:")
        st.image(compressed_final)