# **Análise de Sentimentos de Tweets**

Este é um projeto de Data Science que treina um modelo de Machine Learning para classificar o sentimento de tweets como **Positivo** ou **Negativo**. O projeto inclui tanto o notebook Jupyter com todo o processo de treinamento quanto um aplicativo web interativo feito com Streamlit para testar o modelo em tempo real.

## **Aplicativo Web (Streamlit)**

O projeto conta com um aplicativo web onde você pode:

1. Digitar um texto qualquer e verificar o sentimento previsto.  
2. Inserir um nome de usuário do Twitter para buscar seus últimos 5 tweets e analisar o sentimento de cada um deles.

### **Como Executar o Aplicativo**

1. **Clone este repositório:**  
   git clone \<url-do-seu-repositorio\>  
   cd \<nome-do-repositorio\>

2. **Crie um ambiente virtual (Recomendado):**  
   python \-m venv venv  
   source venv/bin/activate  \# No Windows: venv\\Scripts\\activate

3. Instale as dependências:  
   (Recomenda-se criar um arquivo requirements.txt com o conteúdo abaixo)  
   pip install \-r requirements.txt

4. **Execute o aplicativo Streamlit:**  
   streamlit run sentiment\_analysis\_pt.py

## **O Modelo de Machine Learning**

O modelo foi treinado utilizando o notebook Twitter\_sentiment\_Analysis.ipynb.

### **1\. Dataset**

Foi utilizado o dataset "Sentiment140", que contém 1.6 milhão de tweets anotados. Você pode encontrar o dataset [aqui no Kaggle](https://www.kaggle.com/datasets/kazanova/sentiment140).

* **Arquivo:** training.1600000.processed.noemoticon.csv  
* **Classes:** 0 (Negativo) e 4 (Positivo), que foram mapeadas para 0 e 1, respectivamente.

### **2\. Pré-processamento e Engenharia de Features**

Para preparar os dados textuais para o modelo, foram aplicadas as seguintes técnicas:

* **Limpeza:** Remoção de caracteres não alfabéticos (pontuação, números, etc.).  
* **Normalização:** Conversão de todo o texto para minúsculas.  
* **Remoção de Stopwords:** Exclusão de palavras comuns (ex: "o", "a", "de", "que") usando a biblioteca NLTK.  
* **Stemming (Radicalização):** Redução das palavras ao seu radical (ex: "andando", "andou" \-\> "and") usando o PorterStemmer.  
* **Vetorização:** Conversão do texto limpo em vetores numéricos usando **TF-IDF** (TfidfVectorizer), que mede a importância de uma palavra em relação a um documento e ao corpus inteiro.

### **3\. Treinamento e Avaliação**

* **Modelo:** Foi utilizado um classificador de **Regressão Logística** (LogisticRegression do Scikit-learn).  
* **Divisão dos Dados:** O dataset foi dividido em 80% para treino e 20% para teste.  
* **Resultado:** O modelo alcançou uma **acurácia de aproximadamente 77.6%** no conjunto de teste.

## **Estrutura do Projeto**

.  
├── sentiment\_analysis\_pt.py    \# O aplicativo web feito com Streamlit  
├── Twitter\_sentiment\_Analysis.ipynb \# Notebook Jupyter com o treinamento do modelo  
├── model.pkl                   \# O modelo de Regressão Logística treinado e salvo  
├── vectorizer.pkl              \# O TfidfVectorizer salvo  
├── requirements.txt            \# Lista de dependências Python (veja abaixo)  
└── README.md                   \# Este arquivo

### **requirements.txt**

streamlit  
pandas  
scikit-learn  
nltk  
ntscraper  
