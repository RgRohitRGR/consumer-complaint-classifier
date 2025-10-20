# Consumer Complaint Text Classification (Traditional ML)

**Simple overview of use/purpose:**
A machine learning model to automatically classify consumer complaint narratives into specific financial product categories.

***

## Description

This project demonstrates a robust, high-performance solution for multi-class text classification using traditional Machine Learning (ML) techniques. We processed the massive Consumer Complaint Database (over 11 million rows) by employing a memory-efficient **chunking method** to overcome local memory constraints. The core of the model uses **Term Frequency-Inverse Document Frequency (TF-IDF)** for feature extraction and a **Linear Support Vector Classifier (LinearSVC)** with **balanced class weighting** to handle the severe data imbalance observed in categories like 'Consumer Loan'. The resulting pipeline achieved a high **Weighted F1-Score of 0.97** and an **Overall Accuracy of 96.49%**, proving the effectiveness of streamlined ML for large-scale text analysis.

***

## Getting Started

### Dependencies

This project requires Python 3.9+ and the following libraries. It is highly recommended to work within a virtual environment.

```bash
# Install core dependencies
pip install pandas scikit-learn nltk numpy

### Installing

1.  **Download the Data:** The raw data is the **Consumer Complaint Database** (e.g., `complaints.csv`). The file path used in the final script was: `"C:/Users/Rohit/Downloads/complaints.csv/complaints.csv"`.
    
2.  **Save the Script:** Save the provided Python code as a file (e.g., `text_classifier.py`) in your desired directory.
    
3.  **File Path Modification:** **You must update the `FILE_PATH` variable** in the Python script to the exact local path where your CSV file is stored.
    
4.  **NLTK Data:** Ensure NLTK resources are downloaded (run these in your Python environment once):
    
    Python
    
        import nltk
        nltk.download(['punkt', 'stopwords', 'wordnet'])
    

### Executing Program

The program is executed directly from your local IDE or terminal.

1.  **Navigate to the script directory** in your terminal.
    
2.  **Run the script:**
    
    ```bash
    
        python text_classifier.py
    ```
    
3.  **Monitor the Output:**
    
    *   The script will display progress as it reads the data in chunks (e.g., "Processed 500000 rows...") to safely extract the target data.
        
    *   It will print the final **Training and Evaluation metrics** upon completion.
        

* * *

## Help

| Problem | Advice / Solution |
| --- | --- |
| out of memory / ParserError | The Chunking method (using CHUNK_SIZE and TOTAL_ROWS_LIMIT) was implemented specifically to avoid this. If the error persists, reduce the TOTAL_ROWS_LIMIT in the script to load less data (e.g., from 500,000 down to 250,000). |
| KeyError (e.g., 'Product') | This means the script cannot find a header name. Solution: Ensure the column names used in usecols ('Product', 'Consumer complaint narrative') are case-sensitive matches to your raw CSV file headers. |
| Slow Training Time | The ML model (LinearSVC) is highly optimized and completed training in 141 seconds. If this is still too slow, consider running the Deep Learning (BERT) model on Google Colab for GPU acceleration. |
| Low F1-Score for 'Consumer Loan' | This is inherent to the data imbalance (it's the smallest class). The model is optimized via class_weight='balanced', which is the best practice for this scenario. |

* * *

## Authors

  **Rohit**