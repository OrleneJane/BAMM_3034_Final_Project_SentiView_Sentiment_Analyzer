
# 💬 SentiView — Real-Time Sentiment Analyzer

**SentiView** is a web-based application that performs real-time sentiment analysis on user-inputted food reviews using advanced Natural Language Processing (NLP) and machine learning models.

Developed by Team SentiView for BAMM 3034 — Spring 2025, Lambton College.

---

## 🚀 Features

- 📝 Text Input — Enter any food review for instant sentiment prediction
- ⚡ Real-time Analysis — Detect Positive, Negative, or Neutral tone
- 📊 Confidence Score — Visual feedback with dynamic confidence level
- ☁️ Word Cloud — Visualize key influencing words
- 📈 Analytics Dashboard — Sentiment trends, stats, and downloadable CSV
- 🐦 Live Twitter Analysis — *(Coming Soon)*

---

## 🧠 NLP & ML Workflow

1. **Preprocessing**
   - Lowercasing, punctuation removal, stopword filtering
   - Tokenization and lemmatization (spaCy)

2. **Vectorization**
   - TF-IDF with bigrams

3. **Model Training**
   - Logistic Regression (chosen for speed, interpretability, and solid accuracy)
   - Achieved **91.2% accuracy** on test data

4. **Evaluation**
   - Confusion matrix, F1-score, K-fold cross-validation

---

## 🔍 Why Logistic Regression + TF-IDF?

We selected **Logistic Regression** with **TF-IDF** for the following reasons:

- ⚡ Fast and Lightweight: Real-time predictions with no server delay
- 🔎 Interpretability: Clear influence of keywords on sentiment
- 📈 Accuracy vs Simplicity Tradeoff: Achieved >91% accuracy without the complexity of deep learning
- 🧪 Well-validated: Performs consistently with classic NLP pipelines

---

## 🐦 Live Tweets Page – Coming Soon

This section is under development.

We plan to integrate **Tweepy** with Twitter API v2 to stream and analyze tweets tagged with #foodreview, #restaurant, or specific brands in real time.

This feature is currently disabled in the deployed version, but the design and UI are ready.

---

## 🛠️ Technologies Used

- **Frontend**: Streamlit + custom CSS
- **Backend**: Python + scikit-learn + pandas
- **Model**: Logistic Regression
- **Visualization**: Matplotlib, Plotly, WordCloud
- **Storage**: CSV-based local database
- **Deployment**: Streamlit Share / Render (optional)

---

## 📂 File Structure

```
📦 SentiView/
├── app.py                    # Streamlit frontend/backend code
├── logistic_pipeline.pkl     # Trained sentiment model
├── sentiment_database.csv    # Local DB for analytics
├── logo.png                  # App logo
├── README.md                 # Project documentation
├── BAMM__3034_Final_Project_SentiView.ipynb  # Model training notebook
```

---

## 🧑‍💻 Team Members

- 🛠️ Rafael Apolinar — *C0932427*  
- 🧠 MJ Magno — *C0932691*  
- 💡 Orlene Jane Khare — *C0932340*  
- 🎯 Kim Russell De Leon — *C0930470*  
- 📊 Rajendhar Reddy Nagam — *S4567890*  

---

## 📷 Screenshots

> Add screenshots of:
> - Home page
> - Results page with word cloud
> - Analytics dashboard
> - “Live Tweets” Coming Soon page

---

## 📌 How to Run Locally

```bash
# Clone the repository
git clone https://github.com/your-username/sentiview.git
cd sentiview

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

---

## 📜 License

This project is for academic use only. All rights reserved to Team SentiView — Lambton College.
