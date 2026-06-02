"""
Flask Backend API for Student Feedback Sentiment Analysis System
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
    nltk.data.find('tokenizers/punkt')
except:
    nltk.download('stopwords')
    nltk.download('punkt')
    nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
# Remove negation words from stopwords
negation_words = {'not', 'no', 'never', 'none', 'nor', 'neither', 'nobody', 'nothing', 'without'}
stop_words = stop_words - negation_words
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    """Clean and preprocess text"""
    if not text:
        return ""
    
    text = str(text).lower()
    
    # Handle negations
    text = re.sub(r'\bnot\s+(\w+)', r'not_\1', text)
    text = re.sub(r'\bn\'t\s+(\w+)', r'not_\1', text)
    
    # Remove special characters
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    words = text.split()
    processed = []
    for word in words:
        if len(word) > 1 and word not in stop_words:
            processed.append(lemmatizer.lemmatize(word))
    
    return ' '.join(processed)

def load_models():
    """Load trained models"""
    global model, vectorizer
    
    try:
        if os.path.exists('sentiment_model.pkl') and os.path.exists('vectorizer.pkl'):
            model = joblib.load('sentiment_model.pkl')
            vectorizer = joblib.load('vectorizer.pkl')
            print("✅ Models loaded successfully!")
            return True
        else:
            print("⚠️ Model files not found. Run: python model_trainer.py")
            return False
    except Exception as e:
        print(f"Error loading models: {e}")
        return False

def load_feedback():
    """Load feedback from file"""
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
    """Save feedback to file"""
    try:
        with open(FEEDBACK_FILE, 'w') as f:
            json.dump(feedback_data, f, indent=2)
        return True
    except Exception as e:
        print(f"Error saving: {e}")
        return False

def get_sentiment_label(code):
    """Convert sentiment code to label"""
    labels = {
        0: {"text": "Negative", "emoji": "😞", "color": "#dc3545"},
        1: {"text": "Neutral", "emoji": "😐", "color": "#ffc107"},
        2: {"text": "Positive", "emoji": "😊", "color": "#28a745"}
    }
    return labels.get(code, {"text": "Unknown", "emoji": "❓", "color": "#6c757d"})

# ============= QUICK FIX FUNCTION =============
def quick_fix_sentiment(text):
    """Quick fallback for obvious cases the model might miss"""
    text_lower = text.lower()
    
    # Strong negative indicators about teachers/people
    strong_negative = [
        'bad people', 'terrible people', 'hate teachers', 'rude teachers',
        'awful teacher', 'mean teacher', 'bad teacher', 'horrible teacher',
        'teachers are bad', 'teachers are terrible', 'professors are bad',
        'instructors are awful', 'staff are rude', 'faculty is terrible'
    ]
    
    # Strong positive indicators about teachers
    strong_positive = [
        'teachers are great', 'teachers are amazing', 'professors are excellent',
        'instructors are wonderful', 'best teacher ever', 'amazing professor'
    ]
    
    for phrase in strong_negative:
        if phrase in text_lower:
            return 0  # Negative
    
    for phrase in strong_positive:
        if phrase in text_lower:
            return 2  # Positive
    
    return None  # Use model prediction

# ============= API ENDPOINTS =============

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'total_feedback': len(feedback_data)
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        feedback_text = data.get('feedback', '')
        if not feedback_text.strip():
            return jsonify({'error': 'Empty feedback'}), 400
        
        # FIRST: Check quick fix for obvious cases
        quick_result = quick_fix_sentiment(feedback_text)
        if quick_result is not None:
            sentiment = get_sentiment_label(quick_result)
            return jsonify({
                'success': True,
                'feedback': feedback_text,
                'sentiment_code': quick_result,
                'sentiment_label': sentiment['text'],
                'sentiment_emoji': sentiment['emoji'],
                'sentiment_color': sentiment['color'],
                'method': 'quick_fix'  # For debugging
            })
        
        # SECOND: Use the trained model
        if model is None or vectorizer is None:
            return jsonify({'error': 'Model not loaded'}), 503
        
        # Preprocess and predict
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
            'sentiment_color': sentiment['color'],
            'method': 'model'  # For debugging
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
        
        if model is None or vectorizer is None:
            return jsonify({'error': 'Model not loaded'}), 503
        
        # Predict sentiment (use same logic as predict endpoint)
        quick_result = quick_fix_sentiment(feedback_text)
        if quick_result is not None:
            prediction = quick_result
            sentiment = get_sentiment_label(prediction)
        else:
            processed = preprocess_text(feedback_text)
            features = vectorizer.transform([processed])
            prediction = model.predict(features)[0]
            sentiment = get_sentiment_label(prediction)
        
        # Save feedback
        entry = {
            'id': len(feedback_data) + 1,
            'feedback_text': feedback_text,
            'sentiment': int(prediction),
            'sentiment_label': sentiment['text'],
            'timestamp': datetime.now().isoformat()
        }
        
        feedback_data.append(entry)
        save_feedback()
        
        return jsonify({
            'success': True,
            'message': 'Feedback submitted successfully',
            'feedback_id': entry['id'],
            'sentiment': sentiment
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/feedback/all', methods=['GET'])
def get_all():
    return jsonify({
        'success': True,
        'total': len(feedback_data),
        'feedback': feedback_data
    })

@app.route('/api/feedback/recent', methods=['GET'])
def get_recent():
    limit = request.args.get('limit', 10, type=int)
    recent = feedback_data[-limit:] if feedback_data else []
    return jsonify({
        'success': True,
        'feedback': recent
    })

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

# Web Dashboard with Working Refresh Button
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
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                padding: 20px;
            }
            .container { max-width: 1000px; margin: 0 auto; }
            h1 { color: white; text-align: center; margin-bottom: 10px; font-size: 2em; }
            .subtitle { text-align: center; color: rgba(255,255,255,0.9); margin-bottom: 30px; }
            .card {
                background: white;
                border-radius: 15px;
                padding: 25px;
                margin-bottom: 20px;
                box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            }
            .card h2 {
                margin-bottom: 20px;
                color: #333;
                border-left: 4px solid #667eea;
                padding-left: 15px;
            }
            .form-group { margin-bottom: 20px; }
            label { display: block; margin-bottom: 8px; font-weight: bold; color: #333; }
            textarea {
                width: 100%;
                padding: 12px;
                border: 2px solid #e0e0e0;
                border-radius: 10px;
                font-size: 14px;
                font-family: inherit;
                resize: vertical;
            }
            textarea:focus { outline: none; border-color: #667eea; }
            button {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border: none;
                padding: 12px 30px;
                border-radius: 25px;
                font-size: 16px;
                cursor: pointer;
                transition: transform 0.2s;
            }
            button:hover { transform: translateY(-2px); }
            .stats-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
                gap: 15px;
                margin-bottom: 20px;
            }
            .stat-card {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 15px;
                border-radius: 10px;
                text-align: center;
            }
            .stat-card h3 { font-size: 14px; margin-bottom: 8px; opacity: 0.9; }
            .stat-number { font-size: 28px; font-weight: bold; }
            .feedback-list { max-height: 400px; overflow-y: auto; }
            .feedback-item {
                border-bottom: 1px solid #eee;
                padding: 15px;
            }
            .feedback-item:hover { background: #f9f9f9; }
            .feedback-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 10px;
                flex-wrap: wrap;
                gap: 10px;
            }
            .sentiment-badge {
                display: inline-block;
                padding: 4px 12px;
                border-radius: 20px;
                font-size: 12px;
                font-weight: bold;
            }
            .positive { background: #d4edda; color: #155724; }
            .neutral { background: #fff3cd; color: #856404; }
            .negative { background: #f8d7da; color: #721c24; }
            .feedback-text { color: #333; margin: 10px 0; }
            .timestamp { font-size: 11px; color: #999; }
            .result {
                margin-top: 15px;
                padding: 15px;
                border-radius: 10px;
                text-align: center;
            }
            .loading { text-align: center; padding: 20px; color: #666; }
            .btn-refresh {
                background: #28a745;
                padding: 8px 20px;
                font-size: 14px;
            }
            .btn-refresh:hover { background: #218838; }
            .refresh-icon {
                display: inline-block;
                animation: none;
            }
            .btn-refresh:active .refresh-icon {
                animation: spin 0.5s ease;
            }
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
            .last-updated {
                font-size: 12px;
                color: #666;
                margin-top: 10px;
                text-align: right;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🎓 Student Feedback Sentiment Analysis System</h1>
            <p class="subtitle">Using Natural Language Processing to understand student opinions</p>
            
            <div class="card">
                <h2>✍️ Submit Your Feedback</h2>
                <div class="form-group">
                    <label for="feedback">Your Feedback:</label>
                    <textarea id="feedback" rows="4" placeholder="Example: The lecturer explains concepts very clearly and the practical sessions are extremely helpful..."></textarea>
                </div>
                <button onclick="submitFeedback()">📤 Submit Feedback</button>
                <div id="result" class="result" style="display: none;"></div>
            </div>
            
            <div class="stats-grid" id="stats">
                <div class="stat-card">
                    <h3>📊 Total Feedback</h3>
                    <div class="stat-number" id="total">0</div>
                </div>
                <div class="stat-card" style="background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);">
                    <h3>😊 Positive</h3>
                    <div class="stat-number" id="positive">0</div>
                </div>
                <div class="stat-card" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
                    <h3>😞 Negative</h3>
                    <div class="stat-number" id="negative">0</div>
                </div>
            </div>
            
            <div class="card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; flex-wrap: wrap; gap: 10px;">
                    <h2>📝 Recent Feedback</h2>
                    <div>
                        <button class="btn-refresh" onclick="refreshData()">
                            <span class="refresh-icon">🔄</span> Refresh
                        </button>
                    </div>
                </div>
                <div id="feedbackList" class="feedback-list">
                    <div class="loading">Loading feedback...</div>
                </div>
                <div class="last-updated" id="lastUpdated"></div>
            </div>
        </div>
        
        <script>
            let autoRefreshInterval;
            
            function updateLastUpdated() {
                const now = new Date();
                const timeString = now.toLocaleTimeString();
                document.getElementById('lastUpdated').innerHTML = `Last updated: ${timeString}`;
            }
            
            async function loadStats() {
                try {
                    const response = await fetch('/api/stats/summary');
                    const data = await response.json();
                    if (data.success) {
                        document.getElementById('total').textContent = data.total;
                        document.getElementById('positive').textContent = data.positive;
                        document.getElementById('negative').textContent = data.negative;
                        console.log('Stats loaded:', data);
                    }
                } catch (error) {
                    console.error('Error loading stats:', error);
                }
            }
            
            async function loadRecentFeedback() {
                try {
                    const response = await fetch('/api/feedback/recent?limit=10');
                    const data = await response.json();
                    const container = document.getElementById('feedbackList');
                    
                    if (data.success && data.feedback.length === 0) {
                        container.innerHTML = '<div class="loading">📭 No feedback yet. Be the first to submit!</div>';
                        return;
                    }
                    
                    if (data.success) {
                        container.innerHTML = data.feedback.map(f => {
                            let badgeClass = f.sentiment_label ? f.sentiment_label.toLowerCase() : 'neutral';
                            let emoji = '';
                            if (badgeClass === 'positive') emoji = '😊';
                            else if (badgeClass === 'negative') emoji = '😞';
                            else emoji = '😐';
                            
                            return `
                                <div class="feedback-item">
                                    <div class="feedback-header">
                                        <strong>Feedback #${f.id}</strong>
                                        <span class="sentiment-badge ${badgeClass}">${emoji} ${f.sentiment_label || 'Neutral'}</span>
                                    </div>
                                    <div class="feedback-text">${escapeHtml(f.feedback_text)}</div>
                                    <div class="timestamp">📅 ${new Date(f.timestamp).toLocaleString()}</div>
                                </div>
                            `;
                        }).join('');
                        console.log('Feedback loaded:', data.feedback.length, 'items');
                    }
                } catch (error) {
                    console.error('Error loading feedback:', error);
                    document.getElementById('feedbackList').innerHTML = '<div class="loading">❌ Error loading feedback. Please refresh.</div>';
                }
            }
            
            async function refreshData() {
                console.log('🔄 Refreshing data...');
                
                const refreshBtn = document.querySelector('.btn-refresh');
                const originalText = refreshBtn.innerHTML;
                refreshBtn.innerHTML = '<span class="refresh-icon">⏳</span> Refreshing...';
                refreshBtn.disabled = true;
                
                try {
                    await Promise.all([loadStats(), loadRecentFeedback()]);
                    updateLastUpdated();
                    console.log('✅ Data refreshed successfully');
                    
                    const resultDiv = document.getElementById('result');
                    const originalDisplay = resultDiv.style.display;
                    resultDiv.style.display = 'block';
                    resultDiv.innerHTML = '<div style="background: #d4edda; color: #155724; padding: 10px; border-radius: 5px;">✅ Data refreshed successfully!</div>';
                    setTimeout(() => {
                        if (originalDisplay === 'none') {
                            resultDiv.style.display = 'none';
                        }
                        resultDiv.innerHTML = '';
                    }, 2000);
                } catch (error) {
                    console.error('Error refreshing data:', error);
                } finally {
                    refreshBtn.innerHTML = originalText;
                    refreshBtn.disabled = false;
                }
            }
            
            async function submitFeedback() {
                const feedbackText = document.getElementById('feedback').value;
                if (!feedbackText.trim()) {
                    alert('Please enter your feedback');
                    return;
                }
                
                const resultDiv = document.getElementById('result');
                resultDiv.style.display = 'block';
                resultDiv.innerHTML = '<div class="loading">🔍 Analyzing your feedback...</div>';
                
                try {
                    const predictResponse = await fetch('/api/predict', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ feedback: feedbackText })
                    });
                    const prediction = await predictResponse.json();
                    
                    if (prediction.success) {
                        resultDiv.innerHTML = `
                            <div style="background: #f0f0f0; border-radius: 10px; padding: 15px;">
                                <div style="font-size: 48px;">${prediction.sentiment_emoji}</div>
                                <div style="font-size: 24px; font-weight: bold; color: ${prediction.sentiment_color}">
                                    Sentiment: ${prediction.sentiment_label}
                                </div>
                            </div>
                        `;
                        
                        await fetch('/api/submit', {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ feedback: feedbackText })
                        });
                        
                        document.getElementById('feedback').value = '';
                        await refreshData();
                        
                        setTimeout(() => {
                            resultDiv.innerHTML = '<div style="background: #d4edda; color: #155724; padding: 10px; border-radius: 5px;">✅ Feedback submitted successfully! Thank you!</div>';
                            setTimeout(() => {
                                resultDiv.style.display = 'none';
                                resultDiv.innerHTML = '';
                            }, 3000);
                        }, 2000);
                    } else {
                        resultDiv.innerHTML = `<div style="color: red;">❌ Error: ${prediction.error}</div>`;
                    }
                } catch (error) {
                    console.error('Error:', error);
                    resultDiv.innerHTML = '<div style="color: red;">❌ Error submitting feedback. Please try again.</div>';
                }
            }
            
            function escapeHtml(text) {
                const div = document.createElement('div');
                div.textContent = text;
                return div.innerHTML;
            }
            
            async function initialize() {
                console.log('🚀 Initializing dashboard...');
                await refreshData();
                
                if (autoRefreshInterval) {
                    clearInterval(autoRefreshInterval);
                }
                autoRefreshInterval = setInterval(refreshData, 30000);
                console.log('⏰ Auto-refresh set to every 30 seconds');
            }
            
            initialize();
        </script>
    </body>
    </html>
    ''')

if __name__ == '__main__':
    print("="*60)
    print("🎓 STUDENT FEEDBACK SENTIMENT ANALYSIS SYSTEM")
    print("="*60)
    
    # Load models
    if not load_models():
        print("\n⚠️ Please run: python model_trainer.py")
        print("Then restart the server.")
        exit(1)
    
    # Load existing feedback
    load_feedback()
    
    print("\n" + "="*60)
    print("✅ SERVER READY!")
    print("="*60)
    print("\n📍 Open your browser and visit:")
    print("   http://localhost:5000/dashboard")
    print("\n📋 Features:")
    print("   • Submit feedback with sentiment analysis")
    print("   • 🔄 Refresh button updates stats and feedback")
    print("   • Auto-refresh every 30 seconds")
    print("   • Real-time sentiment detection")
    print("   • Quick fix for obvious phrases like 'teachers are bad people'")
    print("\n⚠️  Press Ctrl+C to stop the server")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)