import json
import pickle
import numpy as np
import random
import nltk
from keras.api.models import load_model
from nltk.stem import WordNetLemmatizer

nltk.download('punkt')
lemmatizer = WordNetLemmatizer()

# Função para carregar modelo, palavras e classes
def carregar_modelo(nome_modelo, nome_base):
    modelo = load_model(f'{nome_modelo}.keras')
    palavras = pickle.load(open(f'{nome_base}_words.pkl', 'rb'))
    classes = pickle.load(open(f'{nome_base}_classes.pkl', 'rb'))
    return modelo, palavras, classes

# Função para transformar uma frase em 'bag of words'
def bag_of_words(frase, palavras):
    frase_palavras = nltk.word_tokenize(frase.lower())
    frase_palavras = [lemmatizer.lemmatize(p) for p in frase_palavras]
    bag = [1 if w in frase_palavras else 0 for w in palavras]
    return np.array(bag)

# Função para prever a classe da frase e responder
def responder(frase, modelo, palavras, classes, intents_path):
    bow = bag_of_words(frase, palavras)
    resultado = modelo.predict(np.array([bow]))[0]
    probabilidade = max(resultado)
    indice = np.argmax(resultado)

    if probabilidade > 0.7:
        tag = classes[indice]

        with open(intents_path, encoding='utf-8') as file:
            intents = json.load(file)

        for intent in intents['intents']:
            if intent['tag'] == tag:
                return random.choice(intent['responses'])
    return "Desculpe, não entendi."

# Carregar ambos os modelos
modelo1, palavras1, classes1 = carregar_modelo('modelo0', 'base0')
modelo2, palavras2, classes2 = carregar_modelo('modeloH1', 'baseH1')

# Exemplo de uso
entrada = input("Você: ")

# Escolher qual modelo usar (exemplo: condicional)
if "produto" in entrada.lower():
    resposta = responder(entrada, modelo1, palavras1, classes1, 'intents.json')
else:
    resposta = responder(entrada, modelo2, palavras2, classes2, 'intentsH1.json')

print("Bot:", resposta)