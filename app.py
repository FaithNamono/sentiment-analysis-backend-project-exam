"""
Flask Backend API for Student Feedback Sentiment Analysis System
With Beautiful Dashboard matching React design
"""

from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
import os
import json
from datetime import datetime
import joblib

app = Flask(__name__)
CORS(app)

# Global variables
model = None
vectorizer = None
feedback_data = []
FEEDBACK_FILE = 'feedback_data.json'

# Text preprocessing
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK data
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)
except:
    print("Note: NLTK data may not be available")

try:
    stop_words = set(stopwords.words('english'))
    negation_words = {'not', 'no', 'never', 'none', 'nor', 'neither', 'nobody', 'nothing', 'without'}
    stop_words = stop_words - negation_words
except:
    stop_words = set()

lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    """Clean and preprocess text"""
    if not text:
        return ""
    
    text = str(text).lower()
    text = re.sub(r'\bnot\s+(\w+)', r'not_\1', text)
    text = re.sub(r'\bn\'t\s+(\w+)', r'not_\1', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    words = text.split()
    processed = []
    for word in words:
        if len(word) > 1 and word not in stop_words:
            try:
                processed.append(lemmatizer.lemmatize(word))
            except:
                processed.append(word)
    
    return ' '.join(processed)

def load_models():
    global model, vectorizer
    try:
        if os.path.exists('sentiment_model.pkl') and os.path.exists('vectorizer.pkl'):
            model = joblib.load('sentiment_model.pkl')
            vectorizer = joblib.load('vectorizer.pkl')
            print("✅ Models loaded successfully!")
            return True
        else:
            print("⚠️ Model files not found")
            return False
    except Exception as e:
        print(f"Error loading models: {e}")
        return False

def load_feedback():
    global feedback_data
    if os.path.exists(FEEDBACK_FILE):
        try:
            with open(FEEDBACK_FILE, 'r') as f:
                feedback_data = json.load(f)
            print(f"📁 Loaded {len(feedback_data)} feedback entries")
        except:
            feedback_data = []
    else:
        feedback_data = []

def save_feedback():
    try:
        with open(FEEDBACK_FILE, 'w') as f:
            json.dump(feedback_data, f, indent=2)
        return True
    except:
        return False

def get_sentiment_label(code):
    labels = {
        0: {"text": "Negative", "emoji": "😞", "color": "#dc3545"},
        1: {"text": "Neutral", "emoji": "😐", "color": "#ffc107"},
        2: {"text": "Positive", "emoji": "😊", "color": "#28a745"}
    }
    return labels.get(code, {"text": "Unknown", "emoji": "❓", "color": "#6c757d"})

def quick_fix_sentiment(text):
    text_lower = text.lower()
    strong_negative = ['bad people', 'terrible people', 'hate teachers', 'rude teachers',
                       'awful teacher', 'mean teacher', 'bad teacher', 'horrible teacher']
    strong_positive = ['teachers are great', 'teachers are amazing', 'best teacher ever',
                       'i love this class', 'excellent course', 'the teacher is amazing']
    
    for phrase in strong_negative:
        if phrase in text_lower:
            return 0
    for phrase in strong_positive:
        if phrase in text_lower:
            return 2
    return None

# API Endpoints
@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        feedback_text = data.get('feedback', '')
        
        if not feedback_text.strip():
            return jsonify({'error': 'Empty feedback'}), 400
        
        quick_result = quick_fix_sentiment(feedback_text)
        if quick_result is not None:
            sentiment = get_sentiment_label(quick_result)
            return jsonify({
                'success': True,
                'feedback': feedback_text,
                'sentiment_code': quick_result,
                'sentiment_label': sentiment['text'],
                'sentiment_emoji': sentiment['emoji'],
                'sentiment_color': sentiment['color']
            })
        
        if model is None or vectorizer is None:
            # Fallback keyword-based
            text = feedback_text.lower()
            pos_words = ['good', 'great', 'excellent', 'amazing', 'love', 'best']
            neg_words = ['bad', 'terrible', 'awful', 'hate', 'worst', 'poor']
            pos_count = sum(1 for w in pos_words if w in text)
            neg_count = sum(1 for w in neg_words if w in text)
            if pos_count > neg_count:
                prediction = 2
            elif neg_count > pos_count:
                prediction = 0
            else:
                prediction = 1
            sentiment = get_sentiment_label(prediction)
            return jsonify({
                'success': True,
                'feedback': feedback_text,
                'sentiment_code': prediction,
                'sentiment_label': sentiment['text'],
                'sentiment_emoji': sentiment['emoji'],
                'sentiment_color': sentiment['color']
            })
        
        processed = preprocess_text(feedback_text)
        features = vectorizer.transform([processed])
        prediction = model.predict(features)[0]
        sentiment = get_sentiment_label(prediction)
        
        return jsonify({
            'success': True,
            'feedback': feedback_text,
            'sentiment_code': int(prediction),
            'sentiment_label': sentiment['text'],
            'sentiment_emoji': sentiment['emoji'],
            'sentiment_color': sentiment['color']
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/submit', methods=['POST'])
def submit():
    try:
        data = request.get_json()
        feedback_text = data.get('feedback', '')
        
        if not feedback_text.strip():
            return jsonify({'error': 'Empty feedback'}), 400
        
        # Get prediction
        quick_result = quick_fix_sentiment(feedback_text)
        if quick_result is not None:
            prediction = quick_result
            sentiment = get_sentiment_label(prediction)
        elif model and vectorizer:
            processed = preprocess_text(feedback_text)
            features = vectorizer.transform([processed])
            prediction = model.predict(features)[0]
            sentiment = get_sentiment_label(prediction)
        else:
            prediction = 1
            sentiment = get_sentiment_label(1)
        
        entry = {
            'id': len(feedback_data) + 1,
            'feedback_text': feedback_text,
            'sentiment': int(prediction),
            'sentiment_label': sentiment['text'],
            'timestamp': datetime.now().isoformat()
        }
        
        feedback_data.append(entry)
        save_feedback()
        
        return jsonify({'success': True, 'message': 'Feedback submitted', 'feedback_id': entry['id']})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/feedback/all', methods=['GET'])
def get_all():
    return jsonify({'success': True, 'total': len(feedback_data), 'feedback': feedback_data})

@app.route('/api/feedback/recent', methods=['GET'])
def get_recent():
    limit = request.args.get('limit', 10, type=int)
    recent = feedback_data[-limit:] if feedback_data else []
    return jsonify({'success': True, 'feedback': recent})

@app.route('/api/stats/summary', methods=['GET'])
def get_stats():
    total = len(feedback_data)
    positive = sum(1 for f in feedback_data if f.get('sentiment') == 2)
    neutral = sum(1 for f in feedback_data if f.get('sentiment') == 1)
    negative = sum(1 for f in feedback_data if f.get('sentiment') == 0)
    
    return jsonify({
        'success': True,
        'total': total,
        'positive': positive,
        'neutral': neutral,
        'negative': negative,
        'positive_percentage': round((positive/total)*100, 2) if total > 0 else 0,
        'neutral_percentage': round((neutral/total)*100, 2) if total > 0 else 0,
        'negative_percentage': round((negative/total)*100, 2) if total > 0 else 0
    })

# Beautiful Dashboard (Matches React design)
@app.route('/')
@app.route('/dashboard')
def dashboard():
    return render_template_string('''
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Student Feedback Sentiment Analysis System</title>
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
            }
            
            .app {
                min-height: 100vh;
                display: flex;
                flex-direction: column;
            }
            
            .app-header {
                background: rgba(255, 255, 255, 0.95);
                padding: 20px;
                box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
            }
            
            .header-content {
                max-width: 1200px;
                margin: 0 auto;
            }
            
            .app-header h1 {
                color: #333;
                font-size: 28px;
                display: flex;
                align-items: center;
                gap: 10px;
            }
            
            .emoji {
                font-size: 32px;
            }
            
            .subtitle {
                color: #666;
                margin-top: 5px;
                font-size: 14px;
            }
            
            .nav-tabs {
                background: white;
                display: flex;
                justify-content: center;
                gap: 10px;
                padding: 10px;
                box-shadow: 0 2px 5px rgba(0, 0, 0, 0.1);
            }
            
            .nav-tabs button {
                padding: 12px 24px;
                font-size: 16px;
                border: none;
                background: transparent;
                cursor: pointer;
                border-radius: 25px;
                transition: all 0.3s ease;
                font-weight: 500;
            }
            
            .nav-tabs button:hover {
                background: #f0f0f0;
            }
            
            .nav-tabs button.active {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
            }
            
            .main-content {
                flex: 1;
                max-width: 1200px;
                margin: 30px auto;
                padding: 0 20px;
                width: 100%;
            }
            
            .app-footer {
                background: rgba(255, 255, 255, 0.95);
                text-align: center;
                padding: 20px;
                margin-top: auto;
                color: #666;
                font-size: 12px;
            }
            
            .card {
                background: white;
                border-radius: 15px;
                padding: 25px;
                box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
                margin-bottom: 20px;
            }
            
            .card h2 {
                margin-bottom: 20px;
                color: #333;
                border-left: 4px solid #667eea;
                padding-left: 15px;
            }
            
            .card-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 20px;
                flex-wrap: wrap;
                gap: 10px;
            }
            
            .instruction-text {
                color: #666;
                margin-bottom: 20px;
            }
            
            .form-group {
                margin-bottom: 20px;
            }
            
            .form-group label {
                display: block;
                margin-bottom: 8px;
                font-weight: 500;
                color: #333;
            }
            
            .form-group textarea {
                width: 100%;
                padding: 12px;
                border: 2px solid #e0e0e0;
                border-radius: 10px;
                font-size: 14px;
                font-family: inherit;
                resize: vertical;
                transition: border-color 0.3s;
            }
            
            .form-group textarea:focus {
                outline: none;
                border-color: #667eea;
            }
            
            .btn-submit {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border: none;
                padding: 12px 30px;
                border-radius: 25px;
                font-size: 16px;
                cursor: pointer;
                transition: transform 0.2s;
            }
            
            .btn-submit:hover {
                transform: translateY(-2px);
            }
            
            .btn-submit:disabled {
                opacity: 0.7;
                cursor: not-allowed;
            }
            
            .btn-refresh {
                background: #28a745;
                color: white;
                border: none;
                padding: 8px 20px;
                border-radius: 20px;
                cursor: pointer;
                font-size: 14px;
                transition: background 0.3s;
            }
            
            .btn-refresh:hover {
                background: #218838;
            }
            
            .stats-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 20px;
                margin-bottom: 30px;
            }
            
            .stat-card {
                background: white;
                border-radius: 15px;
                padding: 20px;
                text-align: center;
                box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1);
                transition: transform 0.3s;
                cursor: pointer;
            }
            
            .stat-card:hover {
                transform: translateY(-5px);
            }
            
            .stat-card h3 {
                font-size: 14px;
                color: #666;
                margin-bottom: 10px;
            }
            
            .stat-number {
                font-size: 36px;
                font-weight: bold;
            }
            
            .stat-card.positive .stat-number {
                color: #28a745;
            }
            
            .stat-card.neutral .stat-number {
                color: #ffc107;
            }
            
            .stat-card.negative .stat-number {
                color: #dc3545;
            }
            
            .stat-card.total .stat-number {
                color: #667eea;
            }
            
            .feedback-list {
                max-height: 500px;
                overflow-y: auto;
            }
            
            .feedback-item {
                border-bottom: 1px solid #eee;
                padding: 15px;
                transition: background 0.2s;
            }
            
            .feedback-item:hover {
                background: #f9f9f9;
            }
            
            .feedback-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 10px;
                flex-wrap: wrap;
                gap: 10px;
            }
            
            .feedback-id {
                font-weight: bold;
                color: #666;
            }
            
            .sentiment-badge {
                display: inline-block;
                padding: 4px 12px;
                border-radius: 20px;
                font-size: 12px;
                font-weight: bold;
            }
            
            .sentiment-badge.positive {
                background: #d4edda;
                color: #155724;
            }
            
            .sentiment-badge.neutral {
                background: #fff3cd;
                color: #856404;
            }
            
            .sentiment-badge.negative {
                background: #f8d7da;
                color: #721c24;
            }
            
            .feedback-text {
                color: #333;
                line-height: 1.5;
                margin: 10px 0;
            }
            
            .feedback-timestamp {
                font-size: 11px;
                color: #999;
            }
            
            .prediction-result {
                margin-top: 20px;
                padding: 20px;
                border-radius: 10px;
                text-align: center;
                animation: fadeIn 0.5s ease;
            }
            
            @keyframes fadeIn {
                from {
                    opacity: 0;
                    transform: translateY(-10px);
                }
                to {
                    opacity: 1;
                    transform: translateY(0);
                }
            }
            
            .result-positive {
                background: #d4edda;
                border: 1px solid #c3e6cb;
            }
            
            .result-neutral {
                background: #fff3cd;
                border: 1px solid #ffeeba;
            }
            
            .result-negative {
                background: #f8d7da;
                border: 1px solid #f5c6cb;
            }
            
            .result-emoji {
                font-size: 48px;
                margin-bottom: 10px;
            }
            
            .result-text {
                font-size: 20px;
                font-weight: bold;
            }
            
            .result-message {
                margin-top: 10px;
                font-size: 14px;
                color: #666;
            }
            
            .error-message {
                margin-top: 20px;
                padding: 15px;
                background: #f8d7da;
                border-radius: 10px;
                color: #721c24;
                text-align: center;
            }
            
            .empty-state {
                text-align: center;
                padding: 40px;
                color: #999;
            }
            
            .empty-state p {
                margin: 10px 0;
            }
            
            @media (max-width: 768px) {
                .nav-tabs button {
                    padding: 8px 16px;
                    font-size: 14px;
                }
                
                .stats-grid {
                    grid-template-columns: repeat(2, 1fr);
                }
                
                .app-header h1 {
                    font-size: 20px;
                }
                
                .card {
                    padding: 15px;
                }
            }
        </style>
    </head>
    <body>
        <div class="app">
            <header class="app-header">
                <div class="header-content">
                    <h1>
                        <span class="emoji">🎓</span>
                        Student Feedback Sentiment Analysis System
                    </h1>
                    <p class="subtitle">
                        Using Natural Language Processing to understand student opinions
                    </p>
                </div>
            </header>
            
            <nav class="nav-tabs">
                <button id="tabSubmit" class="active" onclick="switchTab('submit')">📝 Submit Feedback</button>
                <button id="tabDashboard" onclick="switchTab('dashboard')">📊 Dashboard</button>
            </nav>
            
            <main class="main-content">
                <!-- Submit Tab -->
                <div id="submitTab">
                    <div class="card">
                        <h2>✍️ Submit Your Feedback</h2>
                        <p class="instruction-text">
                            Share your thoughts about the course, lecturer, facilities, or learning experience.
                            Your feedback helps us improve!
                        </p>
                        
                        <form id="feedbackForm">
                            <div class="form-group">
                                <label for="feedback">Your Feedback:</label>
                                <textarea id="feedback" rows="5" placeholder="Example: The lecturer explains concepts very clearly and the practical sessions are extremely helpful..."></textarea>
                            </div>
                            <button type="button" class="btn-submit" onclick="submitFeedback()">📤 Submit Feedback</button>
                        </form>
                        
                        <div id="predictionResult" style="display: none;"></div>
                        <div id="submitError" class="error-message" style="display: none;"></div>
                    </div>
                </div>
                
                <!-- Dashboard Tab -->
                <div id="dashboardTab" style="display: none;">
                    <div class="stats-grid" id="statsGrid">
                        <div class="stat-card total">
                            <h3>📊 Total Feedback</h3>
                            <div class="stat-number" id="total">0</div>
                        </div>
                        <div class="stat-card positive">
                            <h3>😊 Positive</h3>
                            <div class="stat-number" id="positive">0</div>
                            <small id="positivePercent">0%</small>
                        </div>
                        <div class="stat-card neutral">
                            <h3>😐 Neutral</h3>
                            <div class="stat-number" id="neutral">0</div>
                            <small id="neutralPercent">0%</small>
                        </div>
                        <div class="stat-card negative">
                            <h3>😞 Negative</h3>
                            <div class="stat-number" id="negative">0</div>
                            <small id="negativePercent">0%</small>
                        </div>
                    </div>
                    
                    <div class="card">
                        <div class="card-header">
                            <h2>📋 Recent Student Feedback</h2>
                            <button class="btn-refresh" onclick="loadDashboardData()">🔄 Refresh</button>
                        </div>
                        <div id="feedbackList" class="feedback-list">
                            <div class="empty-state">
                                <p>📭 No feedback submitted yet.</p>
                                <p>Be the first to share your thoughts!</p>
                            </div>
                        </div>
                    </div>
                </div>
            </main>
            
            <footer class="app-footer">
                <p>
                    Women's Institute of Technology and Innovation | Diploma in Computer Science
                    <br />
                    Nakatudde Harriet & Namono Faith | 2024
                </p>
            </footer>
        </div>
        
        <script>
            let currentTab = 'submit';
            
            function switchTab(tab) {
                currentTab = tab;
                const submitTab = document.getElementById('submitTab');
                const dashboardTab = document.getElementById('dashboardTab');
                const tabSubmit = document.getElementById('tabSubmit');
                const tabDashboard = document.getElementById('tabDashboard');
                
                if (tab === 'submit') {
                    submitTab.style.display = 'block';
                    dashboardTab.style.display = 'none';
                    tabSubmit.classList.add('active');
                    tabDashboard.classList.remove('active');
                } else {
                    submitTab.style.display = 'none';
                    dashboardTab.style.display = 'block';
                    tabSubmit.classList.remove('active');
                    tabDashboard.classList.add('active');
                    loadDashboardData();
                }
            }
            
            async function submitFeedback() {
                const feedbackText = document.getElementById('feedback').value;
                if (!feedbackText.trim()) {
                    showError('Please enter your feedback');
                    return;
                }
                
                const resultDiv = document.getElementById('predictionResult');
                const errorDiv = document.getElementById('submitError');
                resultDiv.style.display = 'block';
                errorDiv.style.display = 'none';
                resultDiv.innerHTML = '<div class="loading" style="text-align:center; padding:20px;">🔍 Analyzing your feedback...</div>';
                
                try {
                    const predictResponse = await fetch('/api/predict', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ feedback: feedbackText })
                    });
                    const prediction = await predictResponse.json();
                    
                    if (prediction.success) {
                        const sentimentClass = prediction.sentiment_label.toLowerCase();
                        resultDiv.innerHTML = `
                            <div class="prediction-result result-${sentimentClass}">
                                <div class="result-emoji">${prediction.sentiment_emoji}</div>
                                <div class="result-text">Sentiment: ${prediction.sentiment_label}</div>
                                <p class="result-message">Your feedback has been recorded. Thank you for sharing!</p>
                            </div>
                        `;
                        
                        await fetch('/api/submit', {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ feedback: feedbackText })
                        });
                        
                        document.getElementById('feedback').value = '';
                        
                        setTimeout(() => {
                            resultDiv.style.display = 'none';
                        }, 5000);
                    } else {
                        showError(prediction.error);
                        resultDiv.style.display = 'none';
                    }
                } catch (error) {
                    console.error('Error:', error);
                    showError('Failed to submit feedback. Please try again.');
                    resultDiv.style.display = 'none';
                }
            }
            
            function showError(message) {
                const errorDiv = document.getElementById('submitError');
                errorDiv.textContent = '❌ ' + message;
                errorDiv.style.display = 'block';
                setTimeout(() => {
                    errorDiv.style.display = 'none';
                }, 5000);
            }
            
            async function loadDashboardData() {
                try {
                    // Load stats
                    const statsResponse = await fetch('/api/stats/summary');
                    const stats = await statsResponse.json();
                    if (stats.success) {
                        document.getElementById('total').textContent = stats.total;
                        document.getElementById('positive').textContent = stats.positive;
                        document.getElementById('neutral').textContent = stats.neutral;
                        document.getElementById('negative').textContent = stats.negative;
                        document.getElementById('positivePercent').textContent = stats.positive_percentage + '%';
                        document.getElementById('neutralPercent').textContent = stats.neutral_percentage + '%';
                        document.getElementById('negativePercent').textContent = stats.negative_percentage + '%';
                    }
                    
                    // Load recent feedback
                    const feedbackResponse = await fetch('/api/feedback/recent?limit=10');
                    const feedbackData = await feedbackResponse.json();
                    const container = document.getElementById('feedbackList');
                    
                    if (feedbackData.success && feedbackData.feedback.length === 0) {
                        container.innerHTML = '<div class="empty-state"><p>📭 No feedback submitted yet.</p><p>Be the first to share your thoughts!</p></div>';
                        return;
                    }
                    
                    if (feedbackData.success) {
                        container.innerHTML = feedbackData.feedback.map(f => {
                            let badgeClass = f.sentiment_label ? f.sentiment_label.toLowerCase() : 'neutral';
                            let emoji = '';
                            if (badgeClass === 'positive') emoji = '😊';
                            else if (badgeClass === 'neutral') emoji = '😐';
                            else emoji = '😞';
                            
                            return `
                                <div class="feedback-item">
                                    <div class="feedback-header">
                                        <span class="feedback-id">Feedback #${f.id}</span>
                                        <span class="sentiment-badge ${badgeClass}">${emoji} ${f.sentiment_label || 'Neutral'}</span>
                                    </div>
                                    <div class="feedback-text">"${escapeHtml(f.feedback_text)}"</div>
                                    <div class="feedback-timestamp">Submitted: ${new Date(f.timestamp).toLocaleString()}</div>
                                </div>
                            `;
                        }).join('');
                    }
                } catch (error) {
                    console.error('Error loading dashboard:', error);
                }
            }
            
            function escapeHtml(text) {
                const div = document.createElement('div');
                div.textContent = text;
                return div.innerHTML;
            }
            
            // Auto-refresh dashboard every 30 seconds when on dashboard tab
            setInterval(() => {
                if (currentTab === 'dashboard') {
                    loadDashboardData();
                }
            }, 30000);
            
            // Initial load
            loadDashboardData();
        </script>
    </body>
    </html>
    ''')

if __name__ == '__main__':
    print("="*60)
    print("🎓 STUDENT FEEDBACK SENTIMENT ANALYSIS SYSTEM")
    print("="*60)
    
    if not load_models():
        print("\n⚠️ Please run: python model_trainer.py")
        print("Then restart the server.")
        exit(1)
    
    load_feedback()
    
    print("\n" + "="*60)
    print("✅ SERVER READY!")
    print("="*60)
    print("\n📍 Open your browser and visit:")
    print("   http://localhost:5000/dashboard")
    print("\n📋 Features:")
    print("   • Submit feedback with sentiment analysis")
    print("   • 📊 Dashboard with statistics")
    print("   • 🔄 Refresh button")
    print("   • Auto-refresh every 30 seconds")
    print("   • Professional UI matching React design")
    print("\n⚠️  Press Ctrl+C to stop the server")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)