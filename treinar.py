import random
import json
import pickle
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer
from keras.api.models import Sequential
from keras.api.layers import Dense, Dropout
from keras.api.optimizers import SGD
import os

nltk.download('punkt')
nltk.download('wordnet')


def treinar_modelo(arquivo_intents, nome_modelo, nome_base):
    lemmatizer = WordNetLemmatizer()

    with open(arquivo_intents, encoding='utf-8') as file:
        intents = json.load(file)

    words = []
    classes = []
    documents = []
    ignore_letters = ['?', '!', '.', ',']

    for intent in intents['intents']:
        for pattern in intent['patterns']:
            word_list = nltk.word_tokenize(pattern.lower())
            words.extend(word_list)
            documents.append((word_list, intent['tag']))
            if intent['tag'] not in classes:
                classes.append(intent['tag'])

    words = [lemmatizer.lemmatize(w.lower()) for w in words if w not in ignore_letters]
    words = sorted(set(words))
    classes = sorted(set(classes))

    # Salvando os dados do vocabulário e classes para esse modelo
    pickle.dump(words, open(f'{nome_base}_words.pkl', 'wb'))
    pickle.dump(classes, open(f'{nome_base}_classes.pkl', 'wb'))

    training = []
    output_empty = [0] * len(classes)

    for document in documents:
        bag = []
        word_patterns = [lemmatizer.lemmatize(w.lower()) for w in document[0]]
        for word in words:
            bag.append(1 if word in word_patterns else 0)

        output_row = list(output_empty)
        output_row[classes.index(document[1])] = 1
        training.append([bag, output_row])

    random.shuffle(training)
    training = np.array(training, dtype=object)

    train_x = list(training[:, 0])
    train_y = list(training[:, 1])

    model = Sequential()
    model.add(Dense(128, input_shape=(len(train_x[0]),), activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(len(train_y[0]), activation='softmax'))

    sgd = SGD(learning_rate=0.001, decay=1e-6, momentum=0.9, nesterov=True)
    model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])

    hist = model.fit(np.array(train_x), np.array(train_y), epochs=500, batch_size=5, verbose=1)

    # Salvando o modelo com nome específico
    model.save(f'{nome_modelo}.keras')
    print(f"Modelo '{nome_modelo}.keras' treinado e salvo com sucesso.")


# Exemplo de uso:
# treinar_modelo('intentsH1.json', 'modeloH1', 'baseH1')
# treinar_modelo('intentsH2.json', 'modeloH2', 'baseH2')
# treinar_modelo('intentsH3.json', 'modeloH3', 'baseH3')
# treinar_modelo('intentsH4.json', 'modeloH4', 'baseH4')
# treinar_modelo('intentsH5.json', 'modeloH5', 'baseH5')
treinar_modelo('intentsH6.json', 'modeloH6', 'baseH6')