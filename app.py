import streamlit as st
import pickle
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords
import nltk
from ntscraper import Nitter

# Baixa as stopwords uma vez, usando o cache do Streamlit
@st.cache_resource
def load_stopwords():
    nltk.download('stopwords')
    return stopwords.words('english')

# Carrega o modelo e o vetorizador uma vez
@st.cache_resource
def load_model_and_vectorizer():
    with open('model.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
    with open('vectorizer.pkl', 'rb') as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)
    return model, vectorizer

# Define a função de previsão de sentimento
def predict_sentiment(text, model, vectorizer, stop_words):
    # Pré-processa o texto
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    text = text.split()
    text = [word for word in text if word not in stop_words]
    text = ' '.join(text)
    text = [text]
    text = vectorizer.transform(text)
    
    # Prevê o sentimento
    sentiment = model.predict(text)
    return "Negative" if sentiment == 0 else "Positive"

# Inicializa o scraper Nitter
@st.cache_resource
def initialize_scraper():
    return Nitter(log_level=1)

# Função para criar um card colorido
def create_card(tweet_text, sentiment):
    color = "green" if sentiment == "Positive" else "red"
    card_html = f"""
    <div style="background-color: {color}; padding: 10px; border-radius: 5px; margin: 10px 0;">
        <h5 style="color: white;">{sentiment} Sentiment</h5>
        <p style="color: white;">{tweet_text}</p>
    </div>
    """
    return card_html

# Lógica principal do aplicativo
def main():
    st.title("Twitter Sentiment Analysis")

    # Carrega stopwords, modelo, vetorizador e scraper apenas uma vez
    stop_words = load_stopwords()
    model, vectorizer = load_model_and_vectorizer()
    scraper = initialize_scraper()

    # Entrada do usuário: ou entrada de texto ou nome de usuário do Twitter
    option = st.selectbox("Escolha uma opção", ["Input text", "Get tweets from user"])
    
    if option == "Input text":
        text_input = st.text_area("Digite o texto para analisar o sentimento")
        if st.button("Analyze"):
            sentiment = predict_sentiment(text_input, model, vectorizer, stop_words)
            st.write(f"Sentiment: {sentiment}")

    elif option == "Get tweets from user":
        username = st.text_input("Digite o nome de usuário do Twitter")
        if st.button("Fetch Tweets"):
            tweets_data = scraper.get_tweets(username, mode='user', number=5)
            if 'tweets' in tweets_data:  # Verifica se a chave 'tweets' existe
                for tweet in tweets_data['tweets']:
                    tweet_text = tweet['text']  # Acessa o texto do tweet
                    sentiment = predict_sentiment(tweet_text, model, vectorizer, stop_words)  # Prevê o sentimento do texto do tweet
                    
                    # Cria e exibe o card colorido para o tweet
                    card_html = create_card(tweet_text, sentiment)
                    st.markdown(card_html, unsafe_allow_html=True)
            else:
                st.write("Nenhum tweet encontrado ou ocorreu um erro.")

if __name__ == "__main__":
    main()
