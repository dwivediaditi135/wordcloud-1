# ==========================
# SOCIAL MEDIA WORDCLOUD APP
# ==========================

import streamlit as st
import pandas as pd
import feedparser
from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Social Media WordCloud Analyzer",
    page_icon="☁️",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.title {
    font-size: 38px;
    font-weight: 700;
    text-align: center;
    color: #4A90E2;
}
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #666;
}
.card {
    background-color: #f8f9fa;
    padding: 25px;
    border-radius: 12px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">Social Media WordCloud Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">TF-IDF • 500–5000 Words • Streamlit UI</div>', unsafe_allow_html=True)
st.write("")

# ---------------- HELPER FUNCTIONS ----------------
def fetch_reddit_posts(topic, limit=500):
    """Fetch Reddit post titles using RSS (No API Key Required)"""
    url = f"https://www.reddit.com/r/all/search.rss?q={topic}&limit={limit}"
    feed = feedparser.parse(
        url,
        request_headers={"User-Agent": "Mozilla/5.0"}
    )
    return [entry.title for entry in feed.entries]

def fetch_twitter_posts(topic, limit=500):
    """Placeholder Twitter data (API required in real case)"""
    st.info("Twitter API not connected. Using sample data.")
    return [f"Tweet about {topic}" for _ in range(limit)]

def fetch_facebook_posts(topic, limit=500):
    """Placeholder Facebook data (API required in real case)"""
    st.info("Facebook API not connected. Using sample data.")
    return [f"Facebook post about {topic}" for _ in range(limit)]

def generate_wordcloud(text_list):
    """Generate TF-IDF based WordCloud"""
    df = pd.DataFrame(text_list, columns=["text"])

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=2000
    )
    tfidf_matrix = vectorizer.fit_transform(df["text"])

    scores = tfidf_matrix.sum(axis=0).A1
    words = vectorizer.get_feature_names_out()
    tfidf_dict = dict(zip(words, scores))

    wc = WordCloud(
        width=900,
        height=450,
        background_color="white",
        colormap="viridis"
    ).generate_from_frequencies(tfidf_dict)

    return wc

def display_wordcloud(wc):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)

# ---------------- TABS ----------------
tab1, tab2, tab3 = st.tabs([
    "🔴 Reddit",
    "🐦 Twitter",
    "📘 Facebook"
])

# ---------------- REDDIT TAB ----------------
with tab1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("🔴 Reddit WordCloud")

    topic = st.text_input("Enter topic:", "silver", key="reddit_topic")
    num_posts = st.slider(
        "Number of posts:",
        500, 5000, 1000, step=100,
        key="reddit_slider"
    )

    if st.button("Generate Reddit WordCloud"):
        with st.spinner("Fetching Reddit posts..."):
            posts = fetch_reddit_posts(topic, num_posts)

            if posts:
                wc = generate_wordcloud(posts)
                display_wordcloud(wc)
            else:
                st.warning("No Reddit posts found.")

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- TWITTER TAB ----------------
with tab2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("🐦 Twitter WordCloud")

    topic = st.text_input("Enter topic:", "silver", key="twitter_topic")
    num_posts = st.slider(
        "Number of tweets:",
        500, 5000, 1000, step=100,
        key="twitter_slider"
    )

    if st.button("Generate Twitter WordCloud"):
        with st.spinner("Fetching Twitter posts..."):
            posts = fetch_twitter_posts(topic, num_posts)
            wc = generate_wordcloud(posts)
            display_wordcloud(wc)

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- FACEBOOK TAB ----------------
with tab3:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("📘 Facebook WordCloud")

    topic = st.text_input("Enter topic:", "silver", key="facebook_topic")
    num_posts = st.slider(
        "Number of posts:",
        500, 5000, 1000, step=100,
        key="facebook_slider"
    )

    if st.button("Generate Facebook WordCloud"):
        with st.spinner("Fetching Facebook posts..."):
            posts = fetch_facebook_posts(topic, num_posts)
            wc = generate_wordcloud(posts)
            display_wordcloud(wc)

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown(
    "<center>Built with ❤️ using Streamlit | TF-IDF | WordCloud</center>",
    unsafe_allow_html=True
)
