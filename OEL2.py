from transformers import pipeline

# Define the three customer reviews
reviews = [
    "The delivery service exceeded my expectations.",
    "The application crashes frequently and is frustrating to use.",
    "Customer support was helpful, but the waiting time was too long."
]



# Using the standard fine-tuned model for sentiment analysis
sentiment_pipeline_distil = pipeline("sentiment-analysis", 
                                     model="distilbert-base-uncased-finetuned-sst-2-english")

print("--- DistilBERT Predictions ---")
distil_results = []
for review in reviews:
    result = sentiment_pipeline_distil(review)[0]
    distil_results.append(result)
    print(f"Review: {review}")
    print(f"Label: {result['label']}, Confidence: {result['score']:.4f}\n")



# Using a popular RoBERTa model fine-tuned on Twitter sentiment (good for general text)
# Note: This model outputs LABEL_0 (Negative), LABEL_1 (Neutral), LABEL_2 (Positive)
sentiment_pipeline_roberta = pipeline("sentiment-analysis", 
                                      model="cardiffnlp/twitter-roberta-base-sentiment-latest")

print("--- RoBERTa Predictions ---")
roberta_results = []
for review in reviews:
    result = sentiment_pipeline_roberta(review)[0]
    roberta_results.append(result)
    # Map the labels to readable format
    label_map = {"LABEL_0": "NEGATIVE", "LABEL_1": "NEUTRAL", "LABEL_2": "POSITIVE"}
    readable_label = label_map[result['label']]
    print(f"Review: {review}")
    print(f"Label: {readable_label}, Confidence: {result['score']:.4f}\n")