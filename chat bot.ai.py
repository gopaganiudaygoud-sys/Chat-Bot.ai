import nltk
import numpy as np
import random
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download punkt tokenizer
nltk.download('punkt')

# Knowledge base
knowledge_text = """
Artificial Intelligence (AI) is the simulation of human intelligence in machines that are programmed to think and learn.

Machine Learning is a subset of AI that allows systems to automatically learn and improve from experience without being explicitly programmed.

Deep Learning is a subset of machine learning that uses neural networks with many layers to analyze complex patterns in data.

Data Science involves extracting insights and knowledge from structured and unstructured data using statistics, machine learning, and data analysis.

Natural Language Processing (NLP) is a field of AI that focuses on the interaction between computers and human language.

Data Analysis is the process of inspecting, cleaning, transforming, and modeling data to discover useful information.

Big Data refers to extremely large datasets that may be analyzed computationally to reveal patterns, trends, and associations.

A chatbot is a software application that simulates human conversation through text or voice interactions.
"""

sent_tokens = nltk.sent_tokenize(knowledge_text)

lemmer = nltk.stem.WordNetLemmatizer()

def LemTokens(tokens):
    return [lemmer.lemmatize(token) for token in tokens]

remove_punct_dict = dict((ord(punct), None) for punct in string.punctuation)

def LemNormalize(text):
    return LemTokens(nltk.word_tokenize(text.lower().translate(remove_punct_dict)))

# Greeting responses
GREETING_INPUTS = ("hello", "hi", "greetings", "hey")
GREETING_RESPONSES = ["Hello!", "Hi there!", "Hey!", "Hello, how can I help you?"]

def greeting(sentence):
    for word in sentence.split():
        if word.lower() in GREETING_INPUTS:
            return random.choice(GREETING_RESPONSES)

def response(user_response):
    sent_tokens.append(user_response)

    TfidfVec = TfidfVectorizer(tokenizer=LemNormalize, stop_words='english')
    tfidf = TfidfVec.fit_transform(sent_tokens)

    vals = cosine_similarity(tfidf[-1], tfidf)
    idx = vals.argsort()[0][-2]

    flat = vals.flatten()
    flat.sort()

    req_tfidf = flat[-2]

    if req_tfidf == 0:
        chatbot_response = "I’m sorry, I don't have enough information about that."
    else:
        chatbot_response = sent_tokens[idx]

    sent_tokens.remove(user_response)
    return chatbot_response

print("AI Chatbot: Hello! Ask me anything about AI, data science, or technology. Type 'bye' to exit.")

while True:
    user_response = input("You: ")
    user_response = user_response.lower()

    if user_response != 'bye':
        if user_response in ['thanks', 'thank you']:
            print("AI Chatbot: You're welcome!")
        else:
            if greeting(user_response) != None:
                print("AI Chatbot:", greeting(user_response))
            else:
                print("AI Chatbot:", response(user_response))
    else:
        print("AI Chatbot: Goodbye! Have a great day.")
        break