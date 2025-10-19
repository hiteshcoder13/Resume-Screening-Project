import streamlit as st
import pickle
import docx
import PyPDF2
import re

# ✅ Load your saved model, vectorizer, and label encoder
model = pickle.load(open('model.pkl', 'rb'))
tfidf = pickle.load(open('transform.pkl', 'rb'))
le = pickle.load(open('label_encoder.pkl', 'rb'))

# ✅ Resume text cleaning function (same as training)
def cleanResume(text):
    text = text.lower()
    text = re.sub(r'http\S+', ' ', text)
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ✅ Extract text from PDF
def extract_text_from_pdf(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ''
    for page in pdf_reader.pages:
        text += page.extract_text() or ''
    return text

# ✅ Extract text from DOCX
def extract_text_from_docx(file):
    doc = docx.Document(file)
    return "\n".join([para.text for para in doc.paragraphs])

# ✅ Extract text from TXT file
def extract_text_from_txt(file):
    try:
        return file.read().decode('utf-8')
    except UnicodeDecodeError:
        return file.read().decode('latin-1')

# ✅ Determine which extraction method to use
def handle_file_upload(uploaded_file):
    extension = uploaded_file.name.split('.')[-1].lower()
    if extension == 'pdf':
        return extract_text_from_pdf(uploaded_file)
    elif extension == 'docx':
        return extract_text_from_docx(uploaded_file)
    elif extension == 'txt':
        return extract_text_from_txt(uploaded_file)
    else:
        raise ValueError("Unsupported file type. Please upload a PDF, DOCX, or TXT file.")

# ✅ Predict category function
def predict_category(resume_text):
    cleaned_text = cleanResume(resume_text)
    vectorized_text = tfidf.transform([cleaned_text])
    prediction = model.predict(vectorized_text)[0]
    predicted_category = le.inverse_transform([prediction])[0]
    return predicted_category

# ✅ Streamlit UI
def main():
    st.set_page_config(page_title="Resume Category Classifier", page_icon="📄", layout="wide")
    st.title("📄 Resume Screening Project")
    st.write("Upload a resume (PDF, DOCX, or TXT) and the app will predict its professional category.")

    uploaded_file = st.file_uploader("Upload Resume", type=["pdf", "docx", "txt"])

    if uploaded_file is not None:
        try:
            resume_text = handle_file_upload(uploaded_file)
            st.success("✅ Resume text extracted successfully!")

            if st.checkbox("Show extracted text"):
                st.text_area("Extracted Resume Text", resume_text, height=300)

            st.subheader("Prediction Result")
            predicted_category = predict_category(resume_text)
            st.write(f"🧠 **Predicted Category:** {predicted_category}")

        except Exception as e:
            st.error(f"Error: {e}")

if __name__ == "__main__":
    main()
