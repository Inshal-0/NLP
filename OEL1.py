import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk import pos_tag

nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')

paragraph = "Artificial intelligence is transforming the world. Machines now understand human language better than ever before. Every day, millions of people interact with AI-powered systems without even realizing it."

sentences = sent_tokenize(paragraph)
words = word_tokenize(paragraph)

print("Total Sentences:", len(sentences))
print("Total Words:", len(words))
print("Sentences:", sentences)

pos_tags = pos_tag(words)

verbs = [word for word, tag in pos_tags if tag.startswith('VB')]
nouns = [word for word, tag in pos_tags if tag.startswith('NN')]

print("\nAll Verbs Found:", list(set(verbs)))
print("All Nouns Found:", list(set(nouns)))

import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

raw_data = [
    "OMG!! cant believe it's 2024 already #NewYear @JohnDoe... lol 😂",
    "Visit: https://example.com for GREAT deals!!! 50% off TODAY only"
]

def preprocess_text(text):
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    emoji_pattern = re.compile("[" u"\U0001F600-\U0001F64F" u"\U0001F300-\U0001F5FF" u"\U0001F680-\U0001F6FF" u"\U0001F1E0-\U0001F1FF" "]+", flags=re.UNICODE)
    text = emoji_pattern.sub(r'', text)
    text = text.lower()
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_words]
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()
    stemmed_tokens = [stemmer.stem(t) for t in tokens]
    lemmatized_tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return tokens, stemmed_tokens, lemmatized_tokens

print("Processing Raw Data:")
for text in raw_data:
    toks, stems, lemmas = preprocess_text(text)
    print(f"\nOriginal: {text}")
    print(f"Cleaned & Tokenized: {toks}")
    print(f"Stemmed: {stems}")
    print(f"Lemmatized: {lemmas}")