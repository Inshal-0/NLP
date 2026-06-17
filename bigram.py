import tarfile
import kagglehub
import os
from collections import defaultdict, Counter

# ============= 1. DOWNLOAD & CORRECT DATASET PATH =============
path = kagglehub.dataset_download("fanbyprinciple/large-movie-dataset-tar")
print("Path to dataset files:", path)

# Correctly locate the 'aclImdb' folder inside the downloaded cache
acl_imdb_path = os.path.join(path, "aclImdb")
sample_data = os.path.join(acl_imdb_path, "train")
sample_test = os.path.join(acl_imdb_path, "test")

# ============= 2. LOAD DATA FUNCTION =============
def load_imdb_data(data_dir):
    texts = []
    labels = []
    for label_type in ["pos", "neg"]:
        dir_name = os.path.join(data_dir, label_type)
        for fname in os.listdir(dir_name):
            if fname.endswith(".txt"):
                with open(os.path.join(dir_name, fname), 'r', encoding='utf-8') as f:
                    texts.append(f.read())
                    labels.append(1 if label_type == "pos" else 0)
    return texts, labels

# ============= 3. LOAD TRAIN & TEST DATA =============
train_texts, train_labels = load_imdb_data(sample_data)
test_texts, test_labels = load_imdb_data(sample_test)

print("Train Samples:", len(train_texts))
print("Test Samples:", len(test_texts))

# ============= 4. BUILD VOCABULARY WITH UNK =============
def build_vocab(texts, min_freq=2):
    word_counts = Counter()
    for text in texts:
        words = text.lower().split()
        word_counts.update(words)
    vocab = set()
    for word, freq in word_counts.items():
        if freq >= min_freq:
            vocab.add(word)
    vocab.add("<UNK>")
    return vocab

vocab = build_vocab(train_texts)

# ============= 5. REPLACE RARE WORDS WITH UNK =============
def replace_unk(texts, vocab):
    new_texts = []
    for text in texts:
        words = text.lower().split()
        new_words = [word if word in vocab else "<UNK>" for word in words]
        new_texts.append(new_words)
    return new_texts

train_data = replace_unk(train_texts, vocab)

# ============= 6. BUILD BIGRAM MODEL =============
def build_bigram_model(data):
    bigram_counts = defaultdict(Counter)
    for words in data:
        for i in range(len(words)-1):
            bigram_counts[words[i]][words[i+1]] += 1
    return bigram_counts

bigram_model = build_bigram_model(train_data)

# ============= 7. PREPROCESS TEST SENTENCE WITH UNK =============
def preprocess_test_sentence(sentence, vocab):
    words = sentence.lower().split()
    return [word if word in vocab else "<UNK>" for word in words]

# ============= 8. NEXT WORD PREDICTION (WITH ADD-1 SMOOTHING) =============
def predict_next_word(word, model, vocab):
    if word not in vocab:
        word = "<UNK>"
    next_words = model[word]
    total = sum(next_words.values())
    vocab_size = len(vocab)
    probs = {}
    for w in vocab:
        count = next_words.get(w, 0)
        probs[w] = (count + 1) / (total + vocab_size)
    return sorted(probs, key=probs.get, reverse=True)[:5]

# ============= 9. TEST THE MODEL =============
sentence = "this film is fantastic"
words = preprocess_test_sentence(sentence, vocab)
predictions = predict_next_word("film", bigram_model, vocab)

print("\nNext word predictions for 'film':")
print(predictions)