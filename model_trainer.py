"""
Optimized Sentiment Model - Compatible with scikit-learn 1.8.0
"""

import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
import joblib
import os
import random
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.utils import shuffle
import warnings
warnings.filterwarnings('ignore')

# Download NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)

class OptimizedSentimentTrainer:
    def __init__(self):
        # Keep stopwords but remove important sentiment words
        self.stop_words = set(stopwords.words('english'))
        # Remove negation and sentiment words from stopwords
        words_to_keep = {'not', 'no', 'never', 'none', 'nor', 'neither', 'without',
                        'very', 'really', 'so', 'too', 'good', 'great', 'bad', 'poor',
                        'love', 'hate', 'amazing', 'terrible', 'awesome', 'awful',
                        'excellent', 'wonderful', 'horrible', 'fantastic', 'best', 'worst'}
        self.stop_words -= words_to_keep
        
        self.lemmatizer = WordNetLemmatizer()
        self.vectorizer = TfidfVectorizer(
            max_features=15000,
            ngram_range=(1, 4),
            min_df=2,
            max_df=0.75,
            sublinear_tf=True
        )
        self.model = None
    
    def preprocess_text(self, text):
        """Enhanced preprocessing with better negation handling"""
        if not text or pd.isna(text):
            return ""
        
        text = str(text).lower()
        
        # Handle multiple negation patterns
        text = re.sub(r'\bnot\s+(\w+)', r'not_\1', text)
        text = re.sub(r'\bn\'t\s+(\w+)', r'not_\1', text)
        text = re.sub(r"\bnever\s+(\w+)", r"never_\1", text)
        text = re.sub(r"\bno\s+(\w+)", r"no_\1", text)
        text = re.sub(r"\bwithout\s+(\w+)", r"without_\1", text)
        
        # Keep exclamation marks
        text = re.sub(r'([!]+)', ' ! ', text)
        
        # Remove other special characters
        text = re.sub(r'[^a-zA-Z\s!]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        words = text.split()
        processed_words = []
        
        for word in words:
            if word == '!':
                processed_words.append('exclamation')
            elif len(word) > 1:  # Changed from >2 to >1 to keep short words
                lemmatized = self.lemmatizer.lemmatize(word)
                if word not in self.stop_words:
                    processed_words.append(lemmatized)
        
        return ' '.join(processed_words)
    
    def load_csv_dataset(self, csv_path='combined_data_6.5k.csv'):
        """Load dataset from CSV file"""
        if not os.path.exists(csv_path):
            print(f"❌ CSV file not found: {csv_path}")
            return [], []
        
        print(f"\n📚 Loading dataset from: {csv_path}")
        df = pd.read_csv(csv_path)
        
        texts = []
        labels = []
        
        for idx, row in df.iterrows():
            review_text = row.get('review_text', '')
            if pd.isna(review_text) or len(str(review_text)) < 10:
                continue
            
            review_text = str(review_text)
            rating_bin = str(row.get('rating_bin', ''))
            
            sentiment = None
            
            if 'Pos' in rating_bin or 'POS' in rating_bin:
                sentiment = 2
            elif 'Neg' in rating_bin or 'NEG' in rating_bin:
                sentiment = 0
            
            if sentiment is None:
                rating_cat = str(row.get('rating_cat', ''))
                if 'Neu' in rating_cat or 'NEU' in rating_cat or 'Conf' in rating_cat:
                    sentiment = 1
                elif 'Pos' in rating_cat:
                    sentiment = 2
                elif 'Neg' in rating_cat:
                    sentiment = 0
            
            if sentiment is not None:
                texts.append(review_text)
                labels.append(sentiment)
        
        print(f"   Loaded {len(texts)} samples from CSV")
        print(f"   Positive: {labels.count(2)}")
        print(f"   Neutral: {labels.count(1)}")
        print(f"   Negative: {labels.count(0)}")
        
        return texts, labels
    
    def create_custom_dataset(self):
        """Create a custom dataset with strong sentiment examples"""
        texts = []
        labels = []
        
        # ========== STRONG POSITIVE EXAMPLES (2) ==========
        positive_examples = [
            "I love this class", "I love this course", "This is the best course ever",
            "The teacher is amazing and very helpful", "Best teacher ever",
            "Excellent course material", "Outstanding professor", "Fantastic learning experience",
            "I really enjoyed this class", "Perfect course", "Great learning experience",
            "Highly recommend this course", "The lecturer explains concepts very clearly",
            "Very informative and engaging", "Excellent facilities and resources",
            "The professor is fantastic", "This course exceeded my expectations",
            "Very well organized course", "The teaching methods are very effective",
            "I learned so much from this course", "Very helpful lecturer", "Great course material",
            "The practical sessions are extremely helpful", "The course structure is well organized",
            "Very supportive staff", "Excellent teaching style", "Wonderful teaching",
            "Absolutely amazing teacher", "Great teacher", "Excellent professor",
            "Love this class", "Amazing course", "Best professor ever",
        ]
        
        # ========== STRONG NEGATIVE EXAMPLES (0) ==========
        negative_examples = [
            "I hate this course", "This course is terrible", "Worst class ever",
            "The lecturer is rude and unhelpful", "Very disappointed with this course",
            "Poor teaching quality", "The professor is awful", "This is horrible",
            "I absolutely hate this class", "Complete waste of time", "Terrible experience",
            "Very poor organization", "The grading is unfair", "No practical sessions",
            "The course content is outdated", "The lecturer is always late",
            "Bad teaching", "Very disappointed", "The instructor doesn't care",
            "Very frustrating course", "The assignments are pointless", "Hate this class",
            "Worst professor ever", "Useless course", "Awful teaching", "Terrible professor",
            "Teachers are bad people",
            "The teachers are terrible people", 
            "The staff are horrible",
            "The instructors are awful",
            "Teachers are rude and disrespectful",
            "The teaching staff is terrible",
            "All the teachers are bad",
            "The professors are mean people",
            "Teachers don't care about students",
            "The instructors are the worst",
        ]
        
        # ========== NEUTRAL EXAMPLES (1) ==========
        neutral_examples = [
            "The course is okay", "Average teaching methods", "The facilities are decent",
            "The lecturer is sometimes helpful", "The course material is satisfactory",
            "Neither good nor bad", "The assignments are manageable", "The pace is acceptable",
            "Overall average experience", "The course meets basic expectations",
            "Nothing exceptional", "It's an average class", "The course is fine",
            "Could be better", "Mediocre at best", "The class is alright", "It's decent enough",
            "Standard course material", "It's acceptable", "Not great not bad",
            "So-so experience", "Just another course", "Nothing special", "Okay course",
        ]
        
        # Add each example many times
        for _ in range(100):
            for example in positive_examples:
                texts.append(example)
                labels.append(2)
            for example in negative_examples:
                texts.append(example)
                labels.append(0)
            for example in neutral_examples:
                texts.append(example)
                labels.append(1)
        
        # Add variations with intensifiers
        intensifiers = ['very ', 'really ', 'absolutely ', 'extremely ']
        for example in positive_examples[:30]:
            for intensifier in intensifiers:
                texts.append(f"{intensifier}{example}")
                labels.append(2)
        
        for example in negative_examples[:30]:
            for intensifier in intensifiers:
                texts.append(f"{intensifier}{example}")
                labels.append(0)
        
        print(f"   Created {len(texts)} custom examples")
        print(f"   Positive: {labels.count(2)}")
        print(f"   Neutral: {labels.count(1)}")
        print(f"   Negative: {labels.count(0)}")
        
        return texts, labels
    
    def train_model(self, csv_path='combined_data_6.5k.csv'):
        """Train the optimized sentiment model"""
        print("\n" + "="*60)
        print("OPTIMIZED SENTIMENT MODEL TRAINING")
        print("Logistic Regression + TF-IDF + Proper Balancing")
        print("="*60)
        
        # Load CSV data
        csv_texts, csv_labels = self.load_csv_dataset(csv_path)
        
        # Load custom data
        custom_texts, custom_labels = self.create_custom_dataset()
        
        # Combine datasets
        all_texts = csv_texts + custom_texts
        all_labels = csv_labels + custom_labels
        
        # SHUFFLE before balancing
        print("\n🔄 Shuffling data...")
        all_texts, all_labels = shuffle(all_texts, all_labels, random_state=42)
        
        print(f"\n📊 Combined dataset: {len(all_texts)} samples")
        print(f"   Positive: {all_labels.count(2)}")
        print(f"   Neutral: {all_labels.count(1)}")
        print(f"   Negative: {all_labels.count(0)}")
        
        # Separate by class
        pos_texts = [all_texts[i] for i in range(len(all_texts)) if all_labels[i] == 2]
        neu_texts = [all_texts[i] for i in range(len(all_texts)) if all_labels[i] == 1]
        neg_texts = [all_texts[i] for i in range(len(all_texts)) if all_labels[i] == 0]
        
        # Find the smallest class size
        min_size = min(len(pos_texts), len(neu_texts), len(neg_texts))
        print(f"\n📊 Balancing to {min_size} samples per class")
        
        # RANDOM SAMPLE instead of taking first N (prevents bias)
        random.seed(42)
        pos_texts = random.sample(pos_texts, min_size)
        neu_texts = random.sample(neu_texts, min_size)
        neg_texts = random.sample(neg_texts, min_size)
        
        # Combine balanced samples
        balanced_texts = pos_texts + neu_texts + neg_texts
        balanced_labels = [2] * min_size + [1] * min_size + [0] * min_size
        
        # Shuffle again
        balanced_texts, balanced_labels = shuffle(balanced_texts, balanced_labels, random_state=42)
        
        print(f"\n📊 Final balanced dataset: {len(balanced_texts)} samples")
        print(f"   Positive: {balanced_labels.count(2)}")
        print(f"   Neutral: {balanced_labels.count(1)}")
        print(f"   Negative: {balanced_labels.count(0)}")
        
        # Preprocess
        print("\n1. Preprocessing text data...")
        processed_texts = []
        for i, text in enumerate(balanced_texts):
            if i % 2000 == 0:
                print(f"   Processing: {i}/{len(balanced_texts)}")
            processed_texts.append(self.preprocess_text(text))
        
        # Split data
        print("\n2. Splitting data...")
        X_train, X_test, y_train, y_test = train_test_split(
            processed_texts, balanced_labels, test_size=0.2, random_state=42, stratify=balanced_labels
        )
        print(f"   Training: {len(X_train)}")
        print(f"   Testing: {len(X_test)}")
        
        # Feature extraction
        print("\n3. Extracting features with TF-IDF...")
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)
        print(f"   Feature shape: {X_train_tfidf.shape}")
        
        # Train Logistic Regression (no multi_class parameter - automatically handled)
        print("\n4. Training Logistic Regression model...")
        self.model = LogisticRegression(
            C=1.5,
            max_iter=3000,
            random_state=42,
            class_weight='balanced'
        )
        self.model.fit(X_train_tfidf, y_train)
        
        # Evaluate
        print("\n5. Evaluating model...")
        y_pred = self.model.predict(X_test_tfidf)
        
        accuracy = accuracy_score(y_test, y_pred) * 100
        
        print("\n" + "="*50)
        print(f"✅ ACCURACY: {accuracy:.2f}%")
        print("="*50)
        print("\n📊 Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Negative', 'Neutral', 'Positive']))
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        print("\n📈 Confusion Matrix:")
        print("                 Predicted")
        print("                 Neg Neu Pos")
        print(f"Actual Negative   {cm[0][0]:4d} {cm[0][1]:4d} {cm[0][2]:4d}")
        print(f"       Neutral    {cm[1][0]:4d} {cm[1][1]:4d} {cm[1][2]:4d}")
        print(f"       Positive   {cm[2][0]:4d} {cm[2][1]:4d} {cm[2][2]:4d}")
        
        return self.model, self.vectorizer
    
    def save_model(self):
        joblib.dump(self.model, 'sentiment_model.pkl')
        joblib.dump(self.vectorizer, 'vectorizer.pkl')
        print("\n💾 Model saved!")
    
    def predict_with_confidence(self, text):
        """Predict sentiment with confidence score"""
        if self.model is None:
            raise ValueError("Model not loaded")
        processed = self.preprocess_text(text)
        features = self.vectorizer.transform([processed])
        
        pred = self.model.predict(features)[0]
        proba = self.model.predict_proba(features)[0]
        confidence = max(proba) * 100
        
        sentiment_map = {0: "Negative", 1: "Neutral", 2: "Positive"}
        emoji_map = {0: "😞", 1: "😐", 2: "😊"}
        
        return {
            'sentiment': sentiment_map[pred],
            'emoji': emoji_map[pred],
            'confidence': round(confidence, 1),
            'probabilities': {
                'negative': round(proba[0] * 100, 1),
                'neutral': round(proba[1] * 100, 1),
                'positive': round(proba[2] * 100, 1)
            }
        }
    
    def predict_single(self, text):
        if self.model is None:
            raise ValueError("Model not loaded")
        processed = self.preprocess_text(text)
        features = self.vectorizer.transform([processed])
        pred = self.model.predict(features)[0]
        return pred, {0: "Negative", 1: "Neutral", 2: "Positive"}[pred]

if __name__ == "__main__":
    print("="*60)
    print("OPTIMIZED SENTIMENT ANALYSIS TRAINER")
    print("Compatible with scikit-learn 1.8.0")
    print("="*60)
    
    # Delete old models
    for f in ['sentiment_model.pkl', 'vectorizer.pkl']:
        if os.path.exists(f):
            os.remove(f)
            print(f"🗑️ Removed {f}")
    
    trainer = OptimizedSentimentTrainer()
    model, vectorizer = trainer.train_model('combined_data_6.5k.csv')
    
    if model is not None:
        trainer.save_model()
        
        # Final test with confidence scores
        print("\n" + "="*60)
        print("FINAL VERIFICATION WITH CONFIDENCE SCORES")
        print("="*60)
        
        test_cases = [
            "I love this class",
            "Excellent course material",
            "Best teacher ever",
            "The teacher is amazing",
            "I hate this course",
            "This course is terrible",
            "Bad teaching",
            "The course is okay",
            "The facilities are decent",
        ]
        
        print("\n📝 Results with Confidence:")
        print("-" * 70)
        for text in test_cases:
            result = trainer.predict_with_confidence(text)
            print(f"\n📝 '{text}'")
            print(f"   → {result['sentiment']} {result['emoji']} (Confidence: {result['confidence']}%)")
        
        # Quick accuracy test
        print("\n" + "="*60)
        print("QUICK ACCURACY TEST")
        print("="*60)
        
        test_pairs = [
            ("I love this class", "Positive"),
            ("Excellent course material", "Positive"),
            ("Best teacher ever", "Positive"),
            ("The teacher is amazing", "Positive"),
            ("I hate this course", "Negative"),
            ("This course is terrible", "Negative"),
            ("Bad teaching", "Negative"),
            ("The course is okay", "Neutral"),
            ("The facilities are decent", "Neutral"),
        ]
        
        correct = 0
        for text, expected in test_pairs:
            _, label = trainer.predict_single(text)
            if label == expected:
                correct += 1
                print(f"✅ '{text}' → {label}")
            else:
                print(f"❌ '{text}' → {label} (Expected: {expected})")
        
        print("\n" + "="*60)
        print(f"✅ ACCURACY: {correct}/{len(test_pairs)} ({correct/len(test_pairs)*100:.1f}%)")
        print("="*60)
        print("\n🎉 Training complete! Run: python app.py")