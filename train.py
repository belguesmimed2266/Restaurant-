import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras_preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences
from keras.models import Model
from keras.layers import Input, LSTM, Dense, Embedding, Attention, Concatenate, Dropout
import pickle
import re

# Load your dataset
print("Loading dataset...")
df = pd.read_csv('dataset.csv')
print(f"Dataset loaded: {len(df)} Q&A pairs")

# Clean text function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s?]', '', text)
    return text

# Prepare questions and answers
questions = df['Question'].apply(clean_text).tolist()
answers = df['Answer'].apply(clean_text).tolist()

# Tokenizer for questions
tokenizer = Tokenizer(filters='', oov_token='<OOV>')
tokenizer.fit_on_texts(questions + answers)
vocab_size = len(tokenizer.word_index) + 1

# Convert questions to sequences
question_sequences = tokenizer.texts_to_sequences(questions)
question_max_len = max(len(x) for x in question_sequences)

# Convert answers to sequences
answer_sequences = tokenizer.texts_to_sequences(answers)
answer_max_len = max(len(x) for x in answer_sequences)

# Pad sequences
question_padded = pad_sequences(question_sequences, maxlen=question_max_len, padding='post')
answer_padded = pad_sequences(answer_sequences, maxlen=answer_max_len, padding='post')

# Create training data
X = question_padded
y = answer_padded

# Build TENSORFLOW model
print("Building model...")
embedding_dim = 256
lstm_units = 128

# ------------------- ENCODER -------------------
encoder_inputs = Input(shape=(question_max_len,))
encoder_embedding = Embedding(vocab_size, embedding_dim)(encoder_inputs)
encoder_lstm = LSTM(lstm_units, return_sequences=True, return_state=True)
encoder_outputs, state_h, state_c = encoder_lstm(encoder_embedding)
encoder_states = [state_h, state_c]

# ------------------- DECODER (TRAINING) -------------------
decoder_inputs = Input(shape=(answer_max_len,))

# ⚡ FIXED: Keep reference to embedding LAYER
decoder_embedding_layer = Embedding(vocab_size, embedding_dim)
decoder_embedding = decoder_embedding_layer(decoder_inputs)

decoder_lstm = LSTM(lstm_units, return_sequences=True, return_state=True)
decoder_outputs, _, _ = decoder_lstm(decoder_embedding, initial_state=encoder_states)

# Attention
attention = Attention()([decoder_outputs, encoder_outputs])
decoder_concat = Concatenate()([decoder_outputs, attention])
decoder_dense = Dense(vocab_size, activation='softmax')
output = decoder_dense(decoder_concat)

# Create model
model = Model([encoder_inputs, decoder_inputs], output)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Prepare decoder input/output for teacher forcing
decoder_input_data = np.zeros_like(answer_padded)
decoder_input_data[:, 1:] = answer_padded[:, :-1]  # Shift by one
decoder_target_data = np.expand_dims(answer_padded, -1)

# Train model
print("Training model...")
history = model.fit(
    [X, decoder_input_data],
    decoder_target_data,
    batch_size=32,
    epochs=100,
    validation_split=0.2,
    verbose=1
)

# ------------------- INFERENCE MODE -------------------

# Encoder inference model
encoder_model = Model(encoder_inputs, [encoder_outputs, state_h, state_c])

# Decoder inference model
decoder_state_input_h = Input(shape=(lstm_units,))
decoder_state_input_c = Input(shape=(lstm_units,))
decoder_states_inputs = [decoder_state_input_h, decoder_state_input_c]

encoder_outputs_input = Input(shape=(question_max_len, lstm_units))

# ⚡ FIXED: Use the embedding LAYER, not a tensor
decoder_inputs_inf = Input(shape=(answer_max_len,))
decoder_embedding_inf = decoder_embedding_layer(decoder_inputs_inf)

decoder_outputs_inf, state_h_inf, state_c_inf = decoder_lstm(
    decoder_embedding_inf, initial_state=decoder_states_inputs
)

attention_inf = Attention()([decoder_outputs_inf, encoder_outputs_input])
decoder_concat_inf = Concatenate()([decoder_outputs_inf, attention_inf])
decoder_outputs_inf = decoder_dense(decoder_concat_inf)

decoder_model = Model(
    [decoder_inputs_inf, encoder_outputs_input] + decoder_states_inputs,
    [decoder_outputs_inf, state_h_inf, state_c_inf]
)

# ------------------- SAVE MODELS & TOKENIZER -------------------
print("Saving model...")
model.save('model/chatbot_model.h5')
encoder_model.save('model/encoder_model.h5')
decoder_model.save('model/decoder_model.h5')

with open('model/tokenizer.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)

with open('model/config.pkl', 'wb') as f:
    pickle.dump({
        'question_max_len': question_max_len,
        'answer_max_len': answer_max_len,
        'vocab_size': vocab_size
    }, f)

print("✅ Model training complete!")
print(f"Vocabulary size: {vocab_size}")
print(f"Max question length: {question_max_len}")
print(f"Max answer length: {answer_max_len}")
