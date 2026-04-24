import streamlit as st
import pickle

# -----------------------------
# Load Model & Vectorizer
# -----------------------------
@st.cache_resource
def load_model():
    model = pickle.load(open("spam_model.pkl", "rb"))
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
    return model, vectorizer

model, cv = load_model()

# -----------------------------
# Prediction Function
# -----------------------------
def predict(message):
    message = message.lower().strip()
    vectorized_input = cv.transform([message])
    prediction = model.predict(vectorized_input)[0]
    return prediction

# -----------------------------
# UI Layout
# -----------------------------
st.set_page_config(page_title="Spam Classifier", page_icon="📧")
st.sidebar.title("👨‍💻 About Developer")

st.sidebar.markdown("""
**Name:** Abdul Samad

**Role:** ML Intern, Arch Technologies
  
**Project:** Email Spam Classifier  

---

### 📌 Description:
    I developed this Email Spam Classification project 
    during my internship at Arch Technologies in the field of 
    Machine Learning. 

                    

---

### 📫 Contact:
- Email: samadssamad106@gmail.com 
- GitHub: https://github.com/samad-codes-web 
""")

st.title("📧 Email Spam Classifier")
print(len(cv.vocabulary_))
st.markdown("Detect whether a message is **Spam** or **Not Spam**")

# User Input
user_input = st.text_area("Enter your message here:")

# -----------------------------
# Prediction Button
# -----------------------------
if st.button("Predict"):
    output = predict(user_input)
    st.markdown(f"<h3> {output}</h3>", unsafe_allow_html=True)
    prob = model.predict_proba(cv.transform([user_input]))[0]
    st.metric("Prediction Confidence:", f"{max(prob)*100:.2f}%")
   

# -----------------------------
# Footer
# COPYRIGHT 
st.markdown(
    """
    <style>
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        text-align: center;
        font-size: 13px;
        color: #FFFFFF;
        padding: 10px;
        background-color: #111827;  /* Dark but different from page */
        border-top: 1px solid #444; /* Clear boundary line */
        box-shadow: 0 -2px 5px rgba(0,0,0,0.5);
    }
    </style>

    <div class="footer">
        © 2026 Abdul Samad Watio. All rights reserved.
    </div>
    """,
    unsafe_allow_html=True
)