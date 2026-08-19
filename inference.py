"""
English -> Japanese Seq2Seq baseline.
Dataset CSV must contain columns: english,japanese
Japanese is tokenized at character/subword level here for simplicity.
For a stronger resume project, replace character tokenization with MeCab/Sudachi.
"""

import re
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

df = pd.read_csv("data/en_ja.csv").dropna()
eng = df["english"].astype(str).tolist()
jpn = ["<start> " + x + " <end>" for x in df["japanese"].astype(str)]

eng_tok = Tokenizer(num_words=20000, filters="")
jpn_tok = Tokenizer(num_words=30000, filters="")
eng_tok.fit_on_texts(eng)
jpn_tok.fit_on_texts(jpn)

X = pad_sequences(eng_tok.texts_to_sequences(eng), padding="post")
Y = pad_sequences(jpn_tok.texts_to_sequences(jpn), padding="post")

decoder_in = Y[:, :-1]
decoder_out = Y[:, 1:]

enc_vocab = len(eng_tok.word_index) + 1
dec_vocab = len(jpn_tok.word_index) + 1
emb = 256
units = 256

enc_inputs = layers.Input(shape=(None,))
enc_emb = layers.Embedding(enc_vocab, emb, mask_zero=True)(enc_inputs)
_, h, c = layers.LSTM(units, return_state=True)(enc_emb)

dec_inputs = layers.Input(shape=(None,))
dec_emb = layers.Embedding(dec_vocab, emb, mask_zero=True)(dec_inputs)
dec_lstm = layers.LSTM(units, return_sequences=True, return_state=True)
dec_out, _, _ = dec_lstm(dec_emb, initial_state=[h, c])
outputs = layers.Dense(dec_vocab, activation="softmax")(dec_out)

model = Model([enc_inputs, dec_inputs], outputs)
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

target = np.expand_dims(decoder_out, -1)
model.fit(
    [X, decoder_in], target,
    batch_size=64, epochs=10, validation_split=0.1
)

model.save("en_ja_seq2seq.keras")
np.save("eng_vocab.npy", eng_tok.word_index, allow_pickle=True)
np.save("jpn_vocab.npy", jpn_tok.word_index, allow_pickle=True)
print("Saved translation model.")
