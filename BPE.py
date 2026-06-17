!pip install -q datasets pandas

import re
import pandas as pd
from datasets import load_dataset



# Using the fixed AG News dataset path
dataset = load_dataset("fancyzhx/ag_news", split="train")
raw_data = dataset["text"][:2000]  # Use 2000 examples for a quick experiment

def clean_text(text):
    text = text.lower()                                 # Step 1: Lowercase
    text = re.sub(r'[^a-z\s]', '', text)                # Step 2: Remove all non-alphabetic chars
    text = re.sub(r'\s+', ' ', text).strip()            # Step 3: Remove extra spaces
    return text

cleaned_data = [clean_text(text) for text in raw_data]



split_point = int(len(cleaned_data) * 0.80)
train_data = cleaned_data[:split_point]
test_data = cleaned_data[split_point:]

print(f"Training set: {len(train_data)} sentences")
print(f"Test set: {len(test_data)} sentences")



def get_vocab_from_corpus(data_list):
    # Converts cleaned sentences into a word-frequency dictionary
    word_freq = {}
    for sentence in data_list:
        for word in sentence.split():
            # Add end-of-word marker and split into space-separated chars
            processed_word = ' '.join(list(word)) + ' </w>'
            word_freq[processed_word] = word_freq.get(processed_word, 0) + 1
    return word_freq

def get_stats(vocab):
    # Count all adjacent symbol pairs
    pairs = {}
    for word, freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols)-1):
            pair = (symbols[i], symbols[i+1])
            pairs[pair] = pairs.get(pair, 0) + freq
    return pairs

def merge_vocab(pair, vocab):
    # Merge the most frequent pair
    new_vocab = {}
    bigram = ' '.join(pair)
    replacement = ''.join(pair)
    for word in freq in vocab.items():
        new_word = word.replace(bigram, replacement)
        new_vocab[new_word] = freq
    return new_vocab

def train_bpe(train_data, num_merges):
    # Trains BPE on the training data and returns the final vocabulary set
    vocab = get_vocab_from_corpus(train_data)
    for _ in range(num_merges):
        pairs = get_stats(vocab)
        if not pairs: break
        best = max(pairs, key=pairs.get)
        vocab = merge_vocab(best, vocab)
    
    # Return the unique subword tokens (without the frequencies)
    vocab_tokens = set()
    for word in vocab:
        vocab_tokens.update(word.split())
    return vocab_tokens



print("\nTraining BPE on Training Data...")
vocab_100 = train_bpe(train_data, num_merges=100)
vocab_500 = train_bpe(train_data, num_merges=500)
vocab_1000 = train_bpe(train_data, num_merges=1000)

print(f"Vocabulary size (100 merges): {len(vocab_100)}")
print(f"Vocabulary size (500 merges): {len(vocab_500)}")
print(f"Vocabulary size (1000 merges): {len(vocab_1000)}")



def tokenize_word(word, vocab_tokens):
    word = list(word)
    tokens = []
    i = 0
    while i < len(word):
        j = len(word)
        found = False
        while j > i:
            subword = ''.join(word[i:j])
            if subword in vocab_tokens:
                tokens.append(subword)
                i = j
                found = True
                break
            j -= 1
        if not found:
            tokens.append(word[i])
            i += 1
    return tokens

def tokenize_sentence(sentence, vocab_tokens):
    final_tokens = []
    for word in sentence.split():
        final_tokens.extend(tokenize_word(word, vocab_tokens))
    return final_tokens


print("\n--- Applying BPE to Unseen Test Data ---")
for i, sentence in enumerate(test_data[:3]):
    print(f"\nORIGINAL TEST SENTENCE {i+1}: {sentence[:80]}...")
    
    tokens_100 = tokenize_sentence(sentence, vocab_100)
    tokens_500 = tokenize_sentence(sentence, vocab_500)
    tokens_1000 = tokenize_sentence(sentence, vocab_1000)
    
    print(f"Tokens (100 merges): {tokens_100[:20]}... ({len(tokens_100)} total tokens)")
    print(f"Tokens (500 merges): {tokens_500[:20]}... ({len(tokens_500)} total tokens)")
    print(f"Tokens (1000 merges): {tokens_1000[:20]}... ({len(tokens_1000)} total tokens)")