import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline
import time
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# --- 1. INITIAL SETUP AND DATA LOADING (CHUNKED) ---
try:
    # --- NLTK Setup ---
    # Ensure you have these NLTK packages installed/downloaded:
    # nltk.download(['punkt', 'stopwords', 'wordnet'])
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    print("NLTK initialized for Pre-processing.")
except Exception as e:
    print(f"Error initializing NLTK: {e}")
    exit()

# 🚨 IMPORTANT: Use your exact file path here 🚨
FILE_PATH = "C:/Users/Rohit/Downloads/complaints.csv/complaints.csv" 
CHUNK_SIZE = 500000  # Load 500k rows at a time
TOTAL_ROWS_LIMIT = 500000 # Stop processing after finding this many relevant rows

start_load_time = time.time()
target_categories = [
    'Credit reporting, repair, or other',
    'Debt collection',
    'Consumer Loan',
    'Mortgage'
]

data_chunks = []
rows_processed = 0
relevant_rows_found = 0

print(f"Starting chunked read with CHUNK_SIZE={CHUNK_SIZE}. Target categories: {target_categories}")

try:
    # Read the file in chunks to avoid 'out of memory' error
    for chunk in pd.read_csv(FILE_PATH, chunksize=CHUNK_SIZE, usecols=['Product', 'Consumer complaint narrative']):
        rows_processed += len(chunk)
        
        # Filter each chunk for the relevant products
        chunk_filtered = chunk[chunk['Product'].isin(target_categories)].copy()
        
        # Filter for non-null narratives immediately
        chunk_filtered.dropna(subset=['Consumer complaint narrative'], inplace=True)
        
        if not chunk_filtered.empty:
            data_chunks.append(chunk_filtered)
            relevant_rows_found += len(chunk_filtered)
            
            # Stop if we have collected enough relevant rows to manage memory
            if relevant_rows_found >= TOTAL_ROWS_LIMIT:
                break
                
        print(f"Processed {rows_processed} rows. Found {relevant_rows_found} relevant complaints...")

except FileNotFoundError:
    print(f"\n🚨 ERROR: File not found at path: {FILE_PATH}. Check your path/filename.")
    exit()
except Exception as e:
    print(f"\n🚨 FATAL ERROR during chunking: {e}")
    print("Try reducing CHUNK_SIZE or check the file integrity.")
    exit()

# Combine all the relevant chunks into a single DataFrame
if data_chunks:
    df = pd.concat(data_chunks, ignore_index=True)
    df = df.iloc[:TOTAL_ROWS_LIMIT].copy() # Ensure we stop at the limit
else:
    print("\n🚨 ERROR: No usable data found in the first several million rows.")
    exit()

print(f"\nTotal usable data loaded. Shape: {df.shape}. Load time: {time.time() - start_load_time:.2f} seconds.")


# --- 2. FINAL CLEANING AND PREPARATION ---

category_map_target = {
    'Credit reporting, repair, or other': 0,
    'Debt collection': 1,
    'Consumer Loan': 2,
    'Mortgage': 3
}

# 🚨 RENAME THE COLUMNS using the original name 🚨
df.rename(
    columns={'Consumer complaint narrative': 'text', 'Product': 'category'}, 
    inplace=True
)

# Map string labels to numerical IDs
df['label'] = df['category'].map(category_map_target)

# --- 3. TEXT PRE-PROCESSING ---

def preprocess_text(text):
    """Performs cleanup, stopword removal, and lemmatization."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text) 
    text = re.sub(r'[^a-z\s]', '', text) 
    words = text.split()
    processed_words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return ' '.join(processed_words)

start_time = time.time()
df['processed_text'] = df['text'].apply(preprocess_text)
print(f"Text Pre-processing complete in {time.time() - start_time:.2f} seconds.")

# --- 4. SPLIT DATA ---

X = df['processed_text']
y = df['label']

# Reconstruct the category map for report names
category_map_reverse = {v: k for k, v in category_map_target.items()}
target_names_list = [category_map_reverse[i] for i in sorted(df['label'].unique())]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y 
)

print(f"Train/Test split complete. Training on {len(X_train)} samples.")


# --- 5. MODEL SELECTION AND TRAINING (LinearSVC) ---

model_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=10000, 
        ngram_range=(1, 2)
    )),
    ('clf', LinearSVC(
        C=1.0, 
        class_weight='balanced', # Handles the severe imbalance
        random_state=42
    ))
])

start_train_time = time.time()
print("\nStarting Model Training (LinearSVC)...")
model_pipeline.fit(X_train, y_train)
end_train_time = time.time()
print(f"Training completed in {end_train_time - start_train_time:.2f} seconds.")

# --- 6. MODEL EVALUATION ---

y_pred = model_pipeline.predict(X_test)

print("\n===================================")
print("Traditional ML (LinearSVC) Evaluation")
print("===================================")

# Print the full classification report
print(classification_report(y_test, y_pred, target_names=target_names_list, zero_division=0))
print(f"Overall Accuracy: {accuracy_score(y_test, y_pred):.4f}")

# --- 7. PREDICTION ---

def predict_new_complaint_ml(complaint_text, pipeline, target_map):
    predicted_label = pipeline.predict([complaint_text])[0]
    return target_map.get(predicted_label, "Unknown Category")

# Example 1: Debt Collection Focus
new_complaint_1 = "I received constant calls from a debt collector regarding a medical bill that was already paid off two months ago. They threatened to garnish my wages."

predicted_category_1 = predict_new_complaint_ml(
    new_complaint_1, 
    model_pipeline, 
    category_map_reverse
)

print("\n--- Final ML Prediction Example ---")
print(f"Complaint: {new_complaint_1}")
print(f"Predicted Category: **{predicted_category_1}**")
