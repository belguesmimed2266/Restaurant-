from flask import Flask, render_template, request, jsonify
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pickle
import re

app = Flask(__name__)

# Load models and tokenizer
print("Loading models...")
model = keras.models.load_model('model/chatbot_model.h5')
encoder_model = keras.models.load_model('model/encoder_model.h5')
decoder_model = keras.models.load_model('model/decoder_model.h5')

with open('model/tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

with open('model/config.pkl', 'rb') as f:
    config = pickle.load(f)

question_max_len = config['question_max_len']
answer_max_len = config['answer_max_len']
vocab_size = config['vocab_size']

# Clean text function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s?]', '', text)
    return text

# Generate response
def generate_response(input_text):
    # Clean and prepare input
    input_text = clean_text(input_text)
    sequence = tokenizer.texts_to_sequences([input_text])
    sequence = tf.keras.preprocessing.sequence.pad_sequences(sequence, maxlen=question_max_len, padding='post')
    
    # Encode input
    encoder_outputs, state_h, state_c = encoder_model.predict(sequence)
    states_value = [state_h, state_c]
    
    # Generate empty target sequence
    target_seq = np.zeros((1, 1))
    target_seq[0, 0] = tokenizer.word_index.get('hello', 1)  # Start token
    
    # Generate response
    stop_condition = False
    decoded_sentence = []
    
    while not stop_condition:
        output_tokens, h, c = decoder_model.predict([target_seq, encoder_outputs] + states_value)
        
        # Get next word
        sampled_token_index = np.argmax(output_tokens[0, -1, :])
        sampled_word = None
        
        for word, index in tokenizer.word_index.items():
            if index == sampled_token_index:
                sampled_word = word
                break
        
        if sampled_word is None or len(decoded_sentence) >= answer_max_len:
            stop_condition = True
        else:
            decoded_sentence.append(sampled_word)
            target_seq = np.zeros((1, 1))
            target_seq[0, 0] = sampled_token_index
            states_value = [h, c]
    
    return ' '.join(decoded_sentence)

# Simple similarity-based fallback
def get_simple_response(input_text):
    # Load dataset for similarity matching
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    
    df = pd.read_csv('dataset.csv')
    input_text = clean_text(input_text)
    
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(df['question'].apply(clean_text).tolist() + [input_text])
    
    cosine_similarities = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()
    most_similar_idx = cosine_similarities.argmax()
    
    if cosine_similarities[most_similar_idx] > 0.3:
        return df.iloc[most_similar_idx]['answer']
    else:
        return "I'm not sure how to answer that. Can you ask something else?"

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.json
        user_message = data.get('message', '').strip()
        
        if not user_message:
            return jsonify({'response': 'Please type something!', 'status': 'error'})
        
        # Try neural network response first
        response = generate_response(user_message)
        
        # If response is too short, use similarity
        if len(response.split()) < 2:
            response = get_simple_response(user_message)
        
        return jsonify({
            'response': response,
            'status': 'success'
        })
        
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({
            'response': get_simple_response(user_message),
            'status': 'success'
        })

if __name__ == '__main__':
    print("Server starting...")
    app.run(debug=True, port=5000)