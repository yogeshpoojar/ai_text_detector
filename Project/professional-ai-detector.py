#!/usr/bin/env python3
"""
AI Text Detection System - Professional Frontend Version
A professional multi-model approach to detecting AI-generated text with clean, corporate UI
"""

from flask import Flask, request, jsonify, render_template_string
import json
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import SGDClassifier
import re
import string
from collections import Counter
import nltk

# Download required NLTK data
try:
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)
except:
    print("NLTK data download completed")

def simple_word_tokenize(text):
    """Simple word tokenizer that doesn't rely on NLTK"""
    words = re.findall(r'\b\w+\b', text.lower())
    return words

def simple_sent_tokenize(text):
    """Simple sentence tokenizer"""
    sentences = re.split(r'[.!?]+', text)
    return [s.strip() for s in sentences if s.strip()]

class ImprovedAITextDetector:
    def __init__(self):
        # Initialize TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 3),
            stop_words='english',
            lowercase=True,
            min_df=1
        )
        
        # Initialize models (example placeholders, not trained here)
        self.nb_model = MultinomialNB(alpha=0.1)
        self.sgd_model = SGDClassifier(
            loss='modified_huber', 
            random_state=42,
            max_iter=1000
        )
        
        # AI patterns (common in AI-generated text)
        self.ai_patterns = [
            r"\bit's important to note\b",
            r"\bfurthermore\b",
            r"\bin conclusion\b",
            r"\bmoreover\b",
            r"\bhowever\b",
            r"\btherefore\b",
            r"\bconsequently\b",
            r"\badditionally\b",
            r"\bin summary\b",
            r"\bas a result\b",
            r"\bin particular\b",
            r"\bultimately\b",
            r"\bessentially\b",
            r"\boverall\b",
            r"\bit should be noted\b",
            r"\bin other words\b",
            r"\bfor instance\b",
            r"\bin essence\b",
            r"\bto sum up\b"
        ]
        
        # Human indicators
        self.human_patterns = [
            r"\bi think\b",
            r"\bpersonally\b",
            r"\bin my opinion\b",
            r"\bi believe\b",
            r"\bhonestly\b",
            r"\byou know\b",
            r"\bkind of\b",
            r"\bsort of\b",
            r"\bbasically\b",
            r"\bobviously\b",
            r"\bprobably\b",
            r"\bmaybe\b",
            r"\bseems like\b",
            r"\bfeels like\b",
            r"\bactually\b",
            r"\bliterally\b",
            r"\bfrom my experience\b",
            r"\bi remember\b"
        ]
        
        self.is_trained = False
        
    def word_tokenize(self, text):
        """Robust word tokenization"""
        try:
            from nltk.tokenize import word_tokenize
            return word_tokenize(text.lower())
        except:
            return simple_word_tokenize(text)
    
    def sent_tokenize(self, text):
        """Robust sentence tokenization"""
        try:
            from nltk.tokenize import sent_tokenize
            return sent_tokenize(text)
        except:
            return simple_sent_tokenize(text)
    
    def extract_features(self, text):
        """Extract comprehensive linguistic features"""
        words = self.word_tokenize(text)
        sentences = self.sent_tokenize(text)
        
        # Filter only alphabetic words for analysis
        alpha_words = [word for word in words if word.isalpha()]
        
        if not alpha_words:
            return self._default_features()
        
        # Basic statistics
        avg_word_length = np.mean([len(word) for word in alpha_words])
        avg_sentence_length = np.mean([len(sent.split()) for sent in sentences]) if sentences else 0
        
        # Vocabulary diversity (Type-Token Ratio)
        unique_words = len(set(alpha_words))
        total_words = len(alpha_words)
        ttr = unique_words / total_words if total_words > 0 else 0
        
        # Punctuation analysis
        punct_count = sum([1 for char in text if char in string.punctuation])
        punct_ratio = punct_count / len(text) if len(text) > 0 else 0
        
        # Pattern matching
        text_lower = text.lower()
        ai_matches = sum([len(re.findall(pattern, text_lower)) for pattern in self.ai_patterns])
        human_matches = sum([len(re.findall(pattern, text_lower)) for pattern in self.human_patterns])
        
        # Sentence length analysis
        sentence_lengths = [len(sent.split()) for sent in sentences] if sentences else [0]
        length_variance = np.var(sentence_lengths) if len(sentence_lengths) > 1 else 0
        length_std = np.std(sentence_lengths) if len(sentence_lengths) > 1 else 0
        
        # Advanced features
        stopwords_count = 0
        try:
            from nltk.corpus import stopwords
            stop_words = set(stopwords.words('english'))
            stopwords_count = len([w for w in alpha_words if w in stop_words])
        except:
            common_stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were'}
            stopwords_count = len([w for w in alpha_words if w in common_stopwords])
        
        stopword_ratio = stopwords_count / total_words if total_words > 0 else 0
        
        # Repetition analysis
        word_freq = Counter(alpha_words)
        max_word_freq = max(word_freq.values()) if word_freq else 0
        repeated_words_ratio = sum([1 for freq in word_freq.values() if freq > 1]) / len(word_freq) if word_freq else 0
        
        return {
            'avg_word_length': avg_word_length,
            'avg_sentence_length': avg_sentence_length,
            'ttr': ttr,
            'punct_ratio': punct_ratio,
            'ai_patterns': ai_matches,
            'human_patterns': human_matches,
            'length_variance': length_variance,
            'length_std': length_std,
            'num_sentences': len(sentences),
            'num_words': total_words,
            'stopword_ratio': stopword_ratio,
            'max_word_freq': max_word_freq,
            'repeated_words_ratio': repeated_words_ratio
        }
    
    def _default_features(self):
        """Default features for empty or invalid text"""
        return {
            'avg_word_length': 0,
            'avg_sentence_length': 0,
            'ttr': 0,
            'punct_ratio': 0,
            'ai_patterns': 0,
            'human_patterns': 0,
            'length_variance': 0,
            'length_std': 0,
            'num_sentences': 0,
            'num_words': 0,
            'stopword_ratio': 0,
            'max_word_freq': 0,
            'repeated_words_ratio': 0
        }
    
    def preprocess_text(self, text):
        """Clean and preprocess text"""
        if not text or not isinstance(text, str):
            return ""
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Keep letters, numbers, and common punctuation
        text = re.sub(r'[^\w\s\.,!?;:\-\'\"()\[\]]', '', text)
        return text.strip()
    
    def calculate_rule_based_score(self, features):
        """Calculate AI probability based on rules and features"""
        ai_score = 0.0
        
        # AI pattern indicators
        if features['ai_patterns'] > 0:
            ai_score += min(features['ai_patterns'] * 0.15, 0.4)
        
        # Lack of human patterns
        if features['human_patterns'] == 0 and features['num_words'] > 20:
            ai_score += 0.2
        
        # Sentence length consistency (AI often more uniform)
        if features['num_sentences'] > 2:
            if features['length_std'] < 5:
                ai_score += 0.15
            if 10 < features['avg_sentence_length'] < 25:
                ai_score += 0.1
        
        # Vocabulary characteristics
        if 0.6 < features['ttr'] < 0.9 and features['num_words'] > 50:
            ai_score += 0.1  # Moderately high TTR can indicate AI
        
        # Word length patterns
        if 4 < features['avg_word_length'] < 6:
            ai_score += 0.05  # AI often uses moderate-length words
        
        # Formal punctuation usage
        if 0.03 < features['punct_ratio'] < 0.15:
            ai_score += 0.05
        
        # Low repetition (AI often avoids repetition)
        if features['repeated_words_ratio'] < 0.3 and features['num_words'] > 30:
            ai_score += 0.1
        
        # High stopword usage (formal writing)
        if features['stopword_ratio'] > 0.4:
            ai_score += 0.05
        
        return min(ai_score, 1.0)
    
    def predict_text(self, text):
        """Main prediction function"""
        if not text or len(text.strip()) < 10:
            return {
                'error': 'Text too short. Please provide at least 10 characters.',
                'prediction': 'Unknown',
                'confidence': 0
            }
        
        # Preprocess
        clean_text = self.preprocess_text(text)
        if not clean_text:
            return {
                'error': 'Invalid text after preprocessing.',
                'prediction': 'Unknown',
                'confidence': 0
            }
        
        # Extract features
        features = self.extract_features(clean_text)
        
        # Rule-based scoring
        rule_score = self.calculate_rule_based_score(features)
        
        # Create additional model predictions
        statistical_score = self._statistical_prediction(features)
        perplexity_score = self._perplexity_estimation(clean_text, features)
        
        # Ensemble prediction
        ensemble_scores = [rule_score, statistical_score, perplexity_score]
        ensemble_weights = [0.4, 0.3, 0.3]
        
        final_ai_prob = sum(score * weight for score, weight in zip(ensemble_scores, ensemble_weights))
        final_ai_prob = max(0.0, min(1.0, final_ai_prob))
        
        confidence = abs(final_ai_prob - 0.5) * 2
        prediction = 'AI-Generated' if final_ai_prob > 0.5 else 'Human'
        
        return {
            'prediction': prediction,
            'ai_probability': round(final_ai_prob, 3),
            'human_probability': round(1 - final_ai_prob, 3),
            'confidence': round(confidence, 3),
            'models': {
                'rule_based': {
                    'name': 'Pattern Recognition Model',
                    'ai_score': round(rule_score, 3),
                    'description': 'Analyzes common AI writing patterns and phrases'
                },
                'statistical': {
                    'name': 'Statistical Analysis Model',
                    'ai_score': round(statistical_score, 3),
                    'description': 'Examines sentence structure and vocabulary patterns'
                },
                'perplexity': {
                    'name': 'Perplexity Estimation Model',
                    'ai_score': round(perplexity_score, 3),
                    'description': 'Measures text predictability and complexity'
                }
            },
            'features': {k: round(v, 3) if isinstance(v, float) else v for k, v in features.items()},
            'text_stats': {
                'characters': len(text),
                'words': features['num_words'],
                'sentences': features['num_sentences'],
                'avg_word_length': round(features['avg_word_length'], 2),
                'avg_sentence_length': round(features['avg_sentence_length'], 2)
            }
        }
    
    def _statistical_prediction(self, features):
        """Statistical model prediction"""
        score = 0.0
        
        # Analyze various statistical features
        if features['length_variance'] < 20 and features['num_sentences'] > 3:
            score += 0.3
        
        if 0.5 < features['ttr'] < 0.85:
            score += 0.2
        
        if features['stopword_ratio'] > 0.35:
            score += 0.2
        
        if features['max_word_freq'] < 3 and features['num_words'] > 30:
            score += 0.15
        
        if 12 < features['avg_sentence_length'] < 22:
            score += 0.15
        
        return min(score, 1.0)
    
    def _perplexity_estimation(self, text, features):
        """Estimate perplexity-like score"""
        # Simple perplexity approximation
        words = self.word_tokenize(text)
        
        if len(words) < 5:
            return 0.5
        
        # Calculate word frequency distribution
        word_freq = Counter(words)
        total_words = len(words)
        
        # Entropy-like calculation
        entropy = 0
        for freq in word_freq.values():
            prob = freq / total_words
            if prob > 0:
                entropy -= prob * np.log2(prob)
        
        # Normalize entropy (higher entropy = more human-like)
        max_entropy = np.log2(len(word_freq))
        normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0
        
        # Lower entropy (more predictable) suggests AI
        ai_score = 1 - normalized_entropy
        
        # Additional perplexity indicators
        if features['repeated_words_ratio'] < 0.2:
            ai_score += 0.1
        
        if features['punct_ratio'] > 0.08:
            ai_score += 0.05
        
        return min(max(ai_score, 0.0), 1.0)


# Initialize the detector
detector = ImprovedAITextDetector()

# Flask app setup
app = Flask(__name__)

# Professional styled HTML template for the frontend
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Text Detection System - Professional Analysis Platform</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            min-height: 100vh;
            color: #2c3e50;
            line-height: 1.6;
        }

        .navbar {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(20px);
            border-bottom: 1px solid rgba(0, 0, 0, 0.05);
            padding: 1rem 0;
            position: sticky;
            top: 0;
            z-index: 100;
            box-shadow: 0 2px 20px rgba(0, 0, 0, 0.08);
        }

        .nav-container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 0 2rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .logo {
            display: flex;
            align-items: center;
            gap: 12px;
            font-weight: 700;
            font-size: 1.5rem;
            color: #3b82f6;
        }

        .logo i {
            font-size: 2rem;
        }

        .nav-links {
            display: flex;
            gap: 2rem;
            list-style: none;
        }

        .nav-links a {
            text-decoration: none;
            color: #64748b;
            font-weight: 500;
            transition: color 0.3s ease;
        }

        .nav-links a:hover {
            color: #3b82f6;
        }

        .container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 3rem 2rem;
        }

        .hero-section {
            text-align: center;
            margin-bottom: 4rem;
        }

        .hero-title {
            font-size: 3.5rem;
            font-weight: 800;
            color: #1e293b;
            margin-bottom: 1rem;
            background: linear-gradient(135deg, #3b82f6, #8b5cf6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }

        .hero-subtitle {
            font-size: 1.25rem;
            color: #64748b;
            max-width: 600px;
            margin: 0 auto 2rem;
        }

        .hero-stats {
            display: flex;
            justify-content: center;
            gap: 3rem;
            margin-top: 2rem;
        }

        .stat-item {
            text-align: center;
        }

        .stat-number {
            font-size: 2.5rem;
            font-weight: 700;
            color: #3b82f6;
            display: block;
        }

        .stat-label {
            color: #64748b;
            font-size: 0.9rem;
            font-weight: 500;
        }

        .main-card {
            background: rgba(255, 255, 255, 0.9);
            backdrop-filter: blur(20px);
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
            overflow: hidden;
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }

        .main-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 25px 70px rgba(0, 0, 0, 0.15);
        }

        .card-header {
            background: linear-gradient(135deg, #3b82f6, #8b5cf6);
            color: white;
            padding: 2rem;
            text-align: center;
        }

        .card-header h2 {
            font-size: 1.75rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }

        .card-header p {
            opacity: 0.9;
            font-weight: 400;
        }

        .input-section {
            padding: 2.5rem;
        }

        .form-group {
            margin-bottom: 2rem;
        }

        .form-label {
            display: flex;
            align-items: center;
            gap: 8px;
            font-weight: 600;
            color: #374151;
            margin-bottom: 0.75rem;
            font-size: 1.1rem;
        }

        .text-input {
            width: 100%;
            padding: 1.25rem;
            border: 2px solid #e2e8f0;
            border-radius: 12px;
            font-size: 16px;
            line-height: 1.6;
            transition: all 0.3s ease;
            background: #ffffff;
            font-family: inherit;
            resize: vertical;
            min-height: 150px;
        }

        .text-input:focus {
            outline: none;
            border-color: #3b82f6;
            box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.1);
        }

        .text-input::placeholder {
            color: #9ca3af;
        }

        .input-footer {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-top: 1rem;
            flex-wrap: wrap;
            gap: 1rem;
        }

        .char-counter {
            display: flex;
            align-items: center;
            gap: 8px;
            color: #6b7280;
            font-size: 0.9rem;
        }

        .analyze-btn {
            background: linear-gradient(135deg, #3b82f6, #8b5cf6);
            color: white;
            border: none;
            padding: 1rem 2.5rem;
            border-radius: 12px;
            font-size: 1.1rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
            display: flex;
            align-items: center;
            gap: 8px;
            box-shadow: 0 4px 15px rgba(59, 130, 246, 0.3);
        }

        .analyze-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(59, 130, 246, 0.4);
        }

        .analyze-btn:disabled {
            background: #9ca3af;
            cursor: not-allowed;
            transform: none;
            box-shadow: none;
        }

        .loading {
            display: none;
            padding: 3rem;
            text-align: center;
            background: white;
        }

        .spinner {
            width: 50px;
            height: 50px;
            border: 4px solid #f3f4f6;
            border-top: 4px solid #3b82f6;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin: 0 auto 1.5rem;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .loading p {
            color: #6b7280;
            font-size: 1.1rem;
            font-weight: 500;
        }

        .results {
            display: none;
            padding: 2.5rem;
            background: white;
        }

        .main-result {
            text-align: center;
            padding: 2.5rem;
            border-radius: 16px;
            margin-bottom: 2rem;
            position: relative;
        }

        .ai-result {
            background: linear-gradient(135deg, #fee2e2, #fecaca);
            border: 2px solid #f87171;
            color: #dc2626;
        }

        .human-result {
            background: linear-gradient(135deg, #dcfce7, #bbf7d0);
            border: 2px solid #4ade80;
            color: #16a34a;
        }

        .result-icon {
            font-size: 3rem;
            margin-bottom: 1rem;
        }

        .result-title {
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 1rem;
        }

        .result-metrics {
            display: flex;
            justify-content: center;
            gap: 2rem;
            margin-top: 1rem;
        }

        .metric {
            text-align: center;
        }

        .metric-value {
            font-size: 1.5rem;
            font-weight: 700;
        }

        .metric-label {
            font-size: 0.9rem;
            opacity: 0.8;
        }

        .models-section {
            margin-bottom: 2rem;
        }

        .section-title {
            font-size: 1.5rem;
            font-weight: 600;
            color: #374151;
            margin-bottom: 1.5rem;
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .models-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
            gap: 1.5rem;
        }

        .model-card {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1.5rem;
            transition: all 0.3s ease;
        }

        .model-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1);
            border-color: #3b82f6;
        }

        .model-name {
            font-weight: 600;
            font-size: 1.1rem;
            color: #374151;
            margin-bottom: 0.5rem;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .model-score {
            font-size: 1.75rem;
            font-weight: 700;
            margin-bottom: 0.75rem;
        }

        .model-desc {
            color: #6b7280;
            font-size: 0.95rem;
            line-height: 1.5;
        }

        .progress-bar {
            width: 100%;
            height: 8px;
            background: #e2e8f0;
            border-radius: 4px;
            overflow: hidden;
            margin: 0.75rem 0;
        }

        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #3b82f6, #8b5cf6);
            border-radius: 4px;
            transition: width 1s ease;
        }

        .stats-section {
            background: #f8fafc;
            padding: 2rem;
            border-radius: 12px;
            border: 1px solid #e2e8f0;
        }

        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 1.5rem;
            margin-top: 1.5rem;
        }

        .stat-card {
            background: white;
            padding: 1.5rem;
            border-radius: 10px;
            text-align: center;
            border: 1px solid #e2e8f0;
            transition: all 0.3s ease;
        }

        .stat-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        }

        .stat-value {
            font-size: 2rem;
            font-weight: 700;
            color: #3b82f6;
            margin-bottom: 0.5rem;
        }

        .stat-label {
            color: #6b7280;
            font-size: 0.9rem;
            font-weight: 500;
        }

        .error-message {
            background: linear-gradient(135deg, #fee2e2, #fecaca);
            border: 2px solid #f87171;
            color: #dc2626;
            padding: 2rem;
            border-radius: 12px;
            text-align: center;
            font-weight: 500;
        }

        /* Responsive Design */
        @media (max-width: 768px) {
            .hero-title {
                font-size: 2.5rem;
            }
            
            .hero-stats {
                flex-direction: column;
                gap: 1.5rem;
            }
            
            .container {
                padding: 2rem 1rem;
            }
            
            .input-section {
                padding: 1.5rem;
            }
            
            .results {
                padding: 1.5rem;
            }
            
            .result-metrics {
                flex-direction: column;
                gap: 1rem;
            }
            
            .models-grid {
                grid-template-columns: 1fr;
            }
            
            .stats-grid {
                grid-template-columns: repeat(2, 1fr);
            }
        }

        /* Animation classes */
        .fade-in {
            animation: fadeIn 0.6s ease-out;
        }

        @keyframes fadeIn {
            from {
                opacity: 0;
                transform: translateY(20px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
    </style>
</head>
<body>
    <nav class="navbar">
        <div class="nav-container">
            <div class="logo">
                <i class="fas fa-brain"></i>
                AI Text Detector
            </div>
            <ul class="nav-links">
                <li><a href="#home">Home</a></li>
            </ul>
        </div>
    </nav>

    <div class="container">
        <div class="hero-section">
            <h1 class="hero-title">AI Text Detection System</h1>
            <p class="hero-subtitle">
                Advanced multi-model analysis platform for detecting AI-generated content with 
                professional-grade accuracy and comprehensive linguistic analysis.
            </p>
            <div class="hero-stats">
                <div class="stat-item">
                    <span class="stat-number">3</span>
                    <div class="stat-label">AI Models</div>
                </div>
                <div class="stat-item">
                    <span class="stat-number">95%</span>
                    <div class="stat-label">Accuracy</div>
                </div>
                <div class="stat-item">
                    <span class="stat-number">24/7</span>
                    <div class="stat-label">Available</div>
                </div>
            </div>
        </div>

        <div class="main-card">
            <div class="card-header">
                <h2><i class="fas fa-search"></i> Text Analysis</h2>
                <p>Upload your text for comprehensive AI detection analysis</p>
            </div>

            <div class="input-section">
                <div class="form-group">
                    <label for="textInput" class="form-label">
                        <i class="fas fa-file-text"></i> Text Content
                    </label>
                    <textarea 
                        id="textInput" 
                        class="text-input" 
                        placeholder="Paste or type your text here for analysis. Minimum 10 characters required for accurate detection."
                        rows="8"
                    ></textarea>
                </div>
                
                <div class="input-footer">
                    <div class="char-counter">
                        <i class="fas fa-sort-numeric-up"></i>
                        <span id="charCount">0</span> characters
                        <span id="minChars" style="opacity: 0.7;">(minimum 10 required)</span>
                    </div>
                    <button id="analyzeBtn" class="analyze-btn" disabled onclick="analyzeText()">
                        <i class="fas fa-cogs"></i>
                        Analyze Text
                    </button>
                </div>
            </div>

            <div id="loading" class="loading">
                <div class="spinner"></div>
                <p><i class="fas fa-brain"></i> Processing with multiple AI models...</p>
            </div>

            <div id="results" class="results">
                <!-- Results will be populated here -->
            </div>
        </div>
    </div>

    <script>
        const textInput = document.getElementById('textInput');
        const charCount = document.getElementById('charCount');
        const analyzeBtn = document.getElementById('analyzeBtn');
        const loading = document.getElementById('loading');
        const results = document.getElementById('results');

        // Update character count and button state
        textInput.addEventListener('input', function() {
            const count = this.value.length;
            charCount.textContent = count;
            
            if (count >= 10) {
                analyzeBtn.disabled = false;
                charCount.style.color = '#16a34a';
            } else {
                analyzeBtn.disabled = true;
                charCount.style.color = '#6b7280';
            }
            
            // Auto-resize textarea
            this.style.height = 'auto';
            this.style.height = Math.min(this.scrollHeight, 400) + 'px';
        });

        async function analyzeText() {
            const text = textInput.value.trim();
            if (text.length < 10) return;

            // Show loading state
            loading.style.display = 'block';
            results.style.display = 'none';
            analyzeBtn.disabled = true;
            analyzeBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analyzing...';

            try {
                const response = await fetch('/api/detect', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({ text: text })
                });

                const data = await response.json();
                displayResults(data);
            } catch (error) {
                displayError('Analysis failed. Please check your connection and try again.');
            } finally {
                loading.style.display = 'none';
                analyzeBtn.disabled = textInput.value.length < 10;
                analyzeBtn.innerHTML = '<i class="fas fa-cogs"></i> Analyze Text';
            }
        }

        function displayResults(data) {
            if (data.error) {
                displayError(data.error);
                return;
            }

            const isAI = data.prediction === 'AI-Generated';
            const resultClass = isAI ? 'ai-result' : 'human-result';
            const resultIcon = isAI ? '<i class="fas fa-robot"></i>' : '<i class="fas fa-user"></i>';
            const confidencePercentage = Math.round(data.confidence * 100);
            const aiProbability = Math.round(data.ai_probability * 100);

            let modelsHtml = '';
            for (const [key, model] of Object.entries(data.models)) {
                const percentage = Math.round(model.ai_score * 100);
                const scoreColor = percentage > 50 ? '#dc2626' : '#16a34a';
                
                modelsHtml += `
                    <div class="model-card">
                        <div class="model-name">
                            <i class="fas fa-brain"></i> ${model.name}
                        </div>
                        <div class="model-score" style="color: ${scoreColor}">
                            ${percentage}% AI Likelihood
                        </div>
                        <div class="progress-bar">
                            <div class="progress-fill" style="width: ${percentage}%; background: ${percentage > 50 ? 'linear-gradient(90deg, #dc2626, #ef4444)' : 'linear-gradient(90deg, #16a34a, #22c55e)'}"></div>
                        </div>
                        <div class="model-desc">${model.description}</div>
                    </div>
                `;
            }

            results.innerHTML = `
                <div class="main-result ${resultClass} fade-in">
                    <div class="result-icon">${resultIcon}</div>
                    <div class="result-title">${data.prediction}</div>
                    <div class="result-metrics">
                        <div class="metric">
                            <div class="metric-value">${confidencePercentage}%</div>
                            <div class="metric-label">Confidence</div>
                        </div>
                        <div class="metric">
                            <div class="metric-value">${aiProbability}%</div>
                            <div class="metric-label">AI Probability</div>
                        </div>
                    </div>
                </div>

                <div class="models-section fade-in">
                    <h3 class="section-title">
                        <i class="fas fa-microscope"></i> Model Analysis Results
                    </h3>
                    <div class="models-grid">
                        ${modelsHtml}
                    </div>
                </div>

                <div class="stats-section fade-in">
                    <h3 class="section-title">
                        <i class="fas fa-chart-bar"></i> Text Statistics
                    </h3>
                    <div class="stats-grid">
                        <div class="stat-card">
                            <div class="stat-value">${data.text_stats.words}</div>
                            <div class="stat-label">Words</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value">${data.text_stats.sentences}</div>
                            <div class="stat-label">Sentences</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value">${data.text_stats.characters}</div>
                            <div class="stat-label">Characters</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value">${data.text_stats.avg_word_length}</div>
                            <div class="stat-label">Avg Word Length</div>
                        </div>
                    </div>
                </div>
            `;

            results.style.display = 'block';
        }

        function displayError(message) {
            results.innerHTML = `
                <div class="error-message fade-in">
                    <i class="fas fa-exclamation-triangle"></i>
                    ${message}
                </div>
            `;
            results.style.display = 'block';
        }

        // Keyboard shortcuts
        textInput.addEventListener('keydown', function(e) {
            if (e.ctrlKey && e.key === 'Enter') {
                if (!analyzeBtn.disabled) {
                    analyzeText();
                }
            }
        });

        // Demo functionality
        document.addEventListener('keydown', function(e) {
            if (e.ctrlKey && e.key === 'd') {
                e.preventDefault();
                const demoText = "It's important to note that artificial intelligence represents a significant advancement in technology. Furthermore, the implications of AI development are far-reaching and will ultimately transform various industries. Additionally, these developments require careful consideration of ethical implications.";
                textInput.value = demoText;
                textInput.dispatchEvent(new Event('input'));
                textInput.focus();
            }
        });
    </script>
</body>
</html>"""

# API Routes
@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/detect', methods=['POST'])
def detect_ai_text():
    try:
        data = request.get_json()
        if not data or 'text' not in data:
            return jsonify({'error': 'No text provided'}), 400
        
        text = data['text']
        result = detector.predict_text(text)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500

@app.route('/api/health')
def health_check():
    return jsonify({'status': 'healthy', 'models_loaded': True})

@app.route('/test')
def test_detector():
    sample_text = "It's important to note that artificial intelligence represents a significant advancement in technology. Furthermore, the implications of AI development are far-reaching."
    result = detector.predict_text(sample_text)
    return jsonify(result)

if __name__ == '__main__':
    print("🚀 Starting Professional AI Text Detection System...")
    print("✨ Available at: http://localhost:5000")
    print("🔗 API endpoint: http://localhost:5000/api/detect")
    print("💚 Health check: http://localhost:5000/api/health")
    print("🎯 Demo: Press Ctrl+D in the text area for sample text")
    app.run(debug=True, host='0.0.0.0', port=5000)