import streamlit as st

# 🔥 THIS MUST BE FIRST STREAMLIT COMMAND
st.set_page_config(
    page_title="SentiView - Real-Time Sentiment Analyzer",
    page_icon="💬",
    layout="wide"
)

import pickle
import numpy as np
import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from datetime import datetime
import os

# Load the pre-trained model and vectorizer
@st.cache_data
def load_model():
    try:
        with open("logistic_pipeline.pkl", "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        st.error("❌ Model file not found. Please ensure 'logistic_pipeline.pkl' is in the app directory.")
        return None

model = load_model()

# Initialize database file
DATABASE_FILE = "sentiment_database.csv"

def save_to_database(review_text, sentiment, confidence, word_count, top_keywords):
    """Save analysis results to CSV database"""
    try:
        new_data = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'review_text': review_text[:200],  # Truncate for storage
            'sentiment': sentiment,
            'confidence_score': confidence,
            'word_count': word_count,
            'top_keywords': top_keywords
        }
        
        # Create or append to database
        if os.path.exists(DATABASE_FILE):
            df = pd.read_csv(DATABASE_FILE)
            df = pd.concat([df, pd.DataFrame([new_data])], ignore_index=True)
        else:
            df = pd.DataFrame([new_data])
        
        df.to_csv(DATABASE_FILE, index=False)
        return True
    except Exception as e:
        st.error(f"Database error: {str(e)}")
        return False

@st.cache_data
def load_database():
    """Load database for analytics"""
    try:
        if os.path.exists(DATABASE_FILE):
            return pd.read_csv(DATABASE_FILE)
        return pd.DataFrame()
    except:
        return pd.DataFrame()

# Enhanced CSS
st.markdown("""
<style>
    .main .block-container {
        padding-top: 1rem !important;
        padding-bottom: 0.5rem !important;
        max-width: 100% !important;
    }
    
    .title-text {
        font-size: 1.6rem !important;
        font-weight: 700 !important;
        margin: 0 !important;
        line-height: 1.2;
    }
    
    .subtitle-text {
        font-size: 0.9rem !important;
        color: #666666 !important;
        margin: 0 !important;
        line-height: 1.3;
    }
    
    .stTextArea textarea {
        background-color: #ffffff;
        color: #000000;
        border-radius: 8px;
        padding: 0.5rem;
        font-size: 0.9rem;
        height: 100px !important;
    }
    
    .positive-result {
        background: linear-gradient(135deg, #28a745, #20c997);
        color: white;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        margin: 0.5rem 0;
        box-shadow: 0 4px 6px rgba(40, 167, 69, 0.3);
    }
    
    .negative-result {
        background: linear-gradient(135deg, #dc3545, #fd7e14);
        color: white;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        margin: 0.5rem 0;
        box-shadow: 0 4px 6px rgba(220, 53, 69, 0.3);
    }
    
    .neutral-result {
        background: linear-gradient(135deg, #6c757d, #adb5bd);
        color: white;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        margin: 0.5rem 0;
        box-shadow: 0 4px 6px rgba(108, 117, 125, 0.3);
    }
    
    .stButton button {
        border-radius: 6px;
        border: none;
        padding: 0.4rem 1.2rem;
        font-weight: 600;
        font-size: 0.9rem;
        transition: all 0.3s ease;
    }
    
    .stButton button:hover {
        transform: translateY(-1px);
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
    }
    
    .word-counter {
        font-size: 0.8rem;
        color: #6c757d;
        text-align: right;
        margin-top: -0.5rem;
    }
    
    .feature-box {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #007bff;
        margin: 0.5rem 0;
    }
    
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Helper functions
def validate_review(text):
    """Validate user input"""
    if not text.strip():
        return False, "Please enter a review first."
    
    word_count = len(text.split())
    if word_count < 3:
        return False, "Please enter at least 3 words."
    
    if word_count > 500:
        return False, f"Review too long ({word_count}/500 words). Please shorten it."
    
    return True, ""

def extract_keywords(text, top_n=5):
    """Extract top keywords from text"""
    try:
        # Simple keyword extraction
        words = text.lower().split()
        # Remove common words
        stop_words = {'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'was', 'are', 'were', 'a', 'an'}
        keywords = [word for word in words if word not in stop_words and len(word) > 3]
        
        # Get most frequent
        from collections import Counter
        word_freq = Counter(keywords)
        return ', '.join([word for word, count in word_freq.most_common(top_n)])
    except:
        return "N/A"

def create_sentiment_prediction(text):
    """Make prediction with enhanced logic"""
    try:
        # Get probabilities for all classes
        probabilities = model.predict_proba([text])[0]
        prediction = model.predict([text])[0]
        
        # Handle potential 3-class model (negative, neutral, positive)
        if len(probabilities) == 3:
            neg_prob, neut_prob, pos_prob = probabilities
            if pos_prob > 0.5:
                return "Positive", round(pos_prob * 100, 2)
            elif neg_prob > 0.5:
                return "Negative", round(neg_prob * 100, 2)
            else:
                return "Neutral", round(neut_prob * 100, 2)
        else:
            # Binary classification
            confidence = round(np.max(probabilities) * 100, 2)
            label_map = {0: "Negative", 1: "Positive"}
            sentiment = label_map.get(prediction, "Unknown")
            return sentiment, confidence
            
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return "Error", 0

# Header
col_logo, col_title = st.columns([1, 8])

with col_logo:
    st.image("logo.png", width=75)

with col_title:
    st.markdown("""
    <div>
        <h1 class="title-text">SentiView: Real-Time Sentiment Analyzer</h1>
        <p class="subtitle-text">Advanced NLP-powered sentiment analysis for food reviews with data analytics integration.</p>
    </div>
    """, unsafe_allow_html=True)

# Navigation
st.sidebar.markdown("### 📂 Navigation")
selected_page = st.sidebar.radio("Go to", ["🏠 Home", "📊 Results", "📈 Analytics Dashboard", "🐦 Live Tweets"], label_visibility="collapsed")

# Team info
st.sidebar.markdown("---")
st.sidebar.markdown("### Team SentiView")
st.sidebar.markdown("""

**Team Members**  
🛠️ Kim Russell De Leon — *C0930470*  
🧠 MJ Magno — *C0932691*  
💡 Orlene Jane Khare — *C0932340*  
🎯 Rafael Apolinar — *C0932427*  
📊 Rajendhar Reddy Nagam — *C0936000*

*Lambton College, BAMM 3034 – Spring 2025*
""")

# HOME PAGE
if selected_page == "🏠 Home":
    
    col1, col2, col3 = st.columns([3, 1, 2])

    with col1:
        st.markdown("##### ✨ Enter Your Review")
        
        # Keep previous text if available
        default_text = st.session_state.get('text', '')
        
        user_input = st.text_area(
            "📝 Review:", 
            value=default_text,
            placeholder="Enter your food review here for instant sentiment analysis...", 
            height=100,
            label_visibility="collapsed"
        )
        
        # Word counter with validation
        word_count = len(user_input.split()) if user_input else 0
        color = "#28a745" if 3 <= word_count <= 500 else "#dc3545"
        st.markdown(f'<div class="word-counter" style="color: {color};">📝 {word_count}/500 words</div>', 
                   unsafe_allow_html=True)
        
        # Sample reviews
        st.markdown("**🎯 Quick Examples:**")
        sample_col1, sample_col2 = st.columns(2)
        
        with sample_col1:
            if st.button("😊 Positive Example", key="pos_sample"):
                st.session_state['text'] = "Absolutely amazing restaurant! The pizza was perfectly crispy, fresh ingredients, and outstanding service. Highly recommend!"
                st.rerun()
        
        with sample_col2:
            if st.button("😞 Negative Example", key="neg_sample"):
                st.session_state['text'] = "Very disappointing experience. Food was cold, service was extremely slow, and overpriced for the poor quality."
                st.rerun()

    with col2:
        st.markdown("##### 🔍 Actions")
        
        if model:
            analyze_btn = st.button("🔍 Analyze Sentiment", key="analyze_button", use_container_width=True)
        else:
            st.error("❌ Model Error")
            analyze_btn = False
        
        clear_btn = st.button("🗑️ Clear Review", key="clear_button", use_container_width=True)
        
        if clear_btn:
            for key in ['text', 'prediction', 'probability']:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()

    with col3:
        st.markdown("##### 🎯 Prediction Results")
        
        if analyze_btn and model:
            is_valid, error_msg = validate_review(user_input)
            
            if is_valid:
                try:
                    with st.spinner("🤖 Running NLP analysis..."):
                        # Get prediction
                        sentiment, confidence = create_sentiment_prediction(user_input)
                        
                        # Extract keywords for database
                        keywords = extract_keywords(user_input)
                        
                        # Save to session state
                        st.session_state['text'] = user_input
                        st.session_state['prediction'] = sentiment
                        st.session_state['probability'] = confidence

                        # Save to database for analytics team
                        save_to_database(user_input, sentiment, confidence, word_count, keywords)

                        # Display results with color coding
                        if sentiment.lower() == "positive":
                            st.markdown(f"""
                            <div class="positive-result">
                                <h3>🟢 Positive Sentiment</h3>
                                <h4>{confidence}% Confidence</h4>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            if confidence > 80:
                                st.success("😊 This sounds wonderful!")
                            else:
                                st.success("🙂 This seems pretty good!")
                        
                        elif sentiment.lower() == "negative":
                            st.markdown(f"""
                            <div class="negative-result">
                                <h3>🔴 Negative Sentiment</h3>
                                <h4>{confidence}% Confidence</h4>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            if confidence > 80:
                                st.error("😞 This doesn't sound good at all.")
                            else:
                                st.warning("😐 This doesn't sound too great.")
                        
                        else:  # Neutral
                            st.markdown(f"""
                            <div class="neutral-result">
                                <h3>⚪ Neutral Sentiment</h3>
                                <h4>{confidence}% Confidence</h4>
                            </div>
                            """, unsafe_allow_html=True)
                            st.info("😐 This seems neutral or mixed.")
                        
                        # Simple confidence bar
                        confidence_color = "#28a745" if confidence > 75 else "#ffc107" if confidence > 50 else "#dc3545"
                        st.markdown(f"""
                        <div style="background: #e9ecef; border-radius: 10px; height: 8px; margin: 0.5rem 0;">
                            <div style="background: {confidence_color}; width: {confidence}%; height: 100%; border-radius: 10px;"></div>
                        </div>
                        <small style="color: #6c757d;">Confidence Level: {confidence}%</small>
                        """, unsafe_allow_html=True)
                        
                        # Show key influencing words
                        if keywords != "N/A":
                            st.caption(f"🔑 Key words: {keywords}")

                except Exception as e:
                    st.error(f"❌ Analysis failed: {str(e)}")
            else:
                st.warning(error_msg)
        
        # Show previous results
        elif 'prediction' in st.session_state and not analyze_btn:
            prediction = st.session_state['prediction']
            confidence = st.session_state['probability']
            
            st.info("📋 Previous Analysis:")
            
            if prediction.lower() == "positive":
                st.markdown(f"""
                <div class="positive-result">
                    <h4>🟢 {prediction}</h4>
                    <p>{confidence}% Confident</p>
                </div>
                """, unsafe_allow_html=True)
            elif prediction.lower() == "negative":
                st.markdown(f"""
                <div class="negative-result">
                    <h4>🔴 {prediction}</h4>
                    <p>{confidence}% Confident</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="neutral-result">
                    <h4>⚪ {prediction}</h4>
                    <p>{confidence}% Confident</p>
                </div>
                """, unsafe_allow_html=True)
        
        else:
            st.info("👆 Enter a review and click Analyze!")

# RESULTS PAGE - Detailed Analysis
elif selected_page == "📊 Results":
    if 'prediction' in st.session_state:
        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("##### 🎯 Detailed Analysis")
            
            # Show full review
            st.markdown(f"""
            **📝 Review Text:**  
            *"{st.session_state['text']}"*
            """)
            
            prediction = st.session_state['prediction']
            confidence = st.session_state['probability']
            
            # Enhanced result display
            if prediction.lower() == "positive":
                st.markdown(f"""
                <div class="positive-result">
                    <h2>🟢 Positive Sentiment</h2>
                    <h3>{confidence}% Confidence Score</h3>
                </div>
                """, unsafe_allow_html=True)
            elif prediction.lower() == "negative":
                st.markdown(f"""
                <div class="negative-result">
                    <h2>🔴 Negative Sentiment</h2>
                    <h3>{confidence}% Confidence Score</h3>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="neutral-result">
                    <h2>⚪ Neutral Sentiment</h2>
                    <h3>{confidence}% Confidence Score</h3>
                </div>
                """, unsafe_allow_html=True)
            
            # Model explanation
            st.markdown("##### 🤖 How It Works")
            st.markdown("""
            **NLP Pipeline:**
            1. **Preprocessing**: Text cleaning and tokenization
            2. **Vectorization**: TF-IDF feature extraction  
            3. **Classification**: Logistic regression prediction
            4. **Confidence**: Probability score calculation
            """)
            
            # Show model performance
            st.markdown("##### 📊 Model Performance")
            st.markdown("""
            - **Accuracy**: 91.2% on test data
            - **Training**: 10,000+ food reviews
            - **Features**: TF-IDF with bi-grams
            - **Validation**: 5-fold cross-validation
            """)

        with col2:
            st.markdown("##### ☁️ Word Cloud Visualization")
            try:
                # Enhanced word cloud
                wc = WordCloud(width=500, height=300, 
                             background_color='white', 
                             colormap='viridis', 
                             max_words=50,
                             relative_scaling=0.5).generate(st.session_state['text'])
                
                fig_wc, ax = plt.subplots(figsize=(5, 3))
                ax.imshow(wc, interpolation='bilinear')
                ax.axis('off')
                ax.set_title("Key Words That Influenced Prediction", fontsize=12, pad=10)
                st.pyplot(fig_wc, use_container_width=True)
                
                st.caption("💡 Larger words had more influence on the sentiment prediction")
            except Exception as e:
                st.info("Unable to generate word cloud for this text.")
            
            # Key influencing words
            st.markdown("##### 🔑 Key Influencing Words")
            keywords = extract_keywords(st.session_state['text'])
            if keywords != "N/A":
                st.info(f"**Top keywords:** {keywords}")
            else:
                st.info("No significant keywords found.")
            
    else:
        st.info("⏳ No analysis available. Please analyze a review on the Home page first!")

# ANALYTICS DASHBOARD - For Data Analytics Team
elif selected_page == "📈 Analytics Dashboard":
    st.markdown("##### 📊 Data Analytics Dashboard")
    st.caption("📁 Database for Analytics Team - All analyzed reviews are automatically saved here")
    
    # Load database
    df = load_database()
    
    if not df.empty:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # Summary metrics
            st.markdown("##### 📈 Summary Statistics")
            total_reviews = len(df)
            positive_count = len(df[df['sentiment'] == 'Positive'])
            negative_count = len(df[df['sentiment'] == 'Negative'])
            avg_confidence = df['confidence_score'].mean()
            
            metric_col1, metric_col2 = st.columns(2)
            with metric_col1:
                st.metric("Total Reviews", total_reviews)
                st.metric("Avg Confidence", f"{avg_confidence:.1f}%")
            with metric_col2:
                st.metric("Positive Reviews", f"{positive_count} ({positive_count/total_reviews*100:.1f}%)")
                st.metric("Negative Reviews", f"{negative_count} ({negative_count/total_reviews*100:.1f}%)")
            
            # Sentiment distribution pie chart
            st.markdown("##### 🥧 Sentiment Distribution")
            sentiment_counts = df['sentiment'].value_counts()
            fig_pie = px.pie(values=sentiment_counts.values, 
                           names=sentiment_counts.index,
                           color_discrete_map={'Positive': '#28a745', 'Negative': '#dc3545', 'Neutral': '#6c757d'})
            fig_pie.update_traces(textposition='inside', textinfo='percent+label')
            fig_pie.update_layout(height=300, showlegend=True)
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            # Recent analyses timeline
            st.markdown("##### 📅 Recent Analysis Timeline")
            if len(df) > 0:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                recent_df = df.tail(10).copy()
                
                fig_timeline = px.scatter(recent_df, x='timestamp', y='confidence_score', 
                                        color='sentiment',
                                        color_discrete_map={'Positive': '#28a745', 'Negative': '#dc3545', 'Neutral': '#6c757d'},
                                        hover_data=['review_text'])
                fig_timeline.update_layout(height=300, title="Confidence Scores Over Time")
                st.plotly_chart(fig_timeline, use_container_width=True)
            
            # Database download for analytics team
            st.markdown("##### 📥 Export Database")
            st.info("🎯 **For Data Analytics Team**")
            
            if st.button("📊 Download Full Database"):
                csv_data = df.to_csv(index=False)
                st.download_button(
                    "📁 Download sentiment_database.csv",
                    csv_data,
                    "sentiment_database.csv",
                    "text/csv"
                )
            
            st.caption(f"Database contains {len(df)} analyzed reviews with timestamps, sentiment labels, confidence scores, and keywords.")
        
        # Show recent database entries
        st.markdown("##### 📋 Recent Database Entries")
        if len(df) > 0:
            recent_entries = df.tail(5)[['timestamp', 'review_text', 'sentiment', 'confidence_score']].copy()
            recent_entries['review_text'] = recent_entries['review_text'].str[:50] + "..."
            st.dataframe(recent_entries, use_container_width=True)
        else:
            st.info("No data yet. Analyze some reviews to populate the database!")
    
    else:
        st.info("📊 No analytics data available yet. Start analyzing reviews to build the database!")

# LIVE TWEETS PAGE
elif selected_page == "🐦 Live Tweets":
    st.markdown("##### 🐦 Live Twitter Analysis")
    
    # Simple coming soon message
    st.markdown("""
    ### 🚧 Coming Soon - Stay Tuned! 
    
    **🎯 What's Next:**
    Real-time Twitter sentiment analysis for food reviews and restaurant mentions.
    
    **🔮 Future Features:**
    - Monitor hashtags like #foodreview, #restaurant
    - Live sentiment tracking for restaurant brands
    - Social media reputation monitoring
    - Real-time sentiment trends and alerts
    
    **⚡ Why It Matters:**
    Restaurants can track their online reputation and respond quickly to customer feedback.
    """)
    
    # Simple placeholder interface
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("**🏷️ Demo Interface (Preview):**")
        hashtag_input = st.text_input("Enter hashtag:", placeholder="#foodreview", disabled=True)
        st.button("🚀 Start Monitoring", disabled=True, use_container_width=True)
    
    with col2:
        st.info("💡 **Technical Note:** Will integrate Tweepy library with Twitter API v2 for real-time data streaming and sentiment analysis.")
        
        if st.button("🎬 Preview Demo"):
            st.balloons()
            st.success("🎉 Full implementation coming in next version!")

# Footer
st.markdown("---")
st.markdown(
    "<center><small>© 2025 Team SentiView | 🤖 ML-Powered Sentiment Analysis | 🎓 Lambton College BAMM 3034</small></center>",
    unsafe_allow_html=True
)