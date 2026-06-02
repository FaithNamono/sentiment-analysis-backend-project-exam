"""
This script creates the model files if they don't exist
Run this first before starting the Flask app
"""

import joblib
import pickle
import os
from model_trainer import SentimentModelTrainer

def create_model_files():
    """Create and save the model and vectorizer files"""
    
    print("="*60)
    print("CREATING MODEL FILES")
    print("="*60)
    
    # Check if files already exist
    if os.path.exists('sentiment_model.pkl') and os.path.exists('vectorizer.pkl'):
        print("\n✅ Model files already exist!")
        print("   - sentiment_model.pkl")
        print("   - vectorizer.pkl")
        response = input("\nDo you want to recreate them? (y/n): ")
        if response.lower() != 'y':
            print("Keeping existing files.")
            return
    
    # Create trainer and train model
    print("\n🔄 Training new model...")
    trainer = SentimentModelTrainer()
    model, vectorizer = trainer.train_model()
    
    # Save the files
    print("\n💾 Saving model files...")
    joblib.dump(model, 'sentiment_model.pkl')
    joblib.dump(vectorizer, 'vectorizer.pkl')
    
    # Verify files were created
    if os.path.exists('sentiment_model.pkl') and os.path.exists('vectorizer.pkl'):
        model_size = os.path.getsize('sentiment_model.pkl') / 1024  # KB
        vectorizer_size = os.path.getsize('vectorizer.pkl') / 1024  # KB
        print(f"\n✅ Files created successfully!")
        print(f"   📁 sentiment_model.pkl - {model_size:.2f} KB")
        print(f"   📁 vectorizer.pkl - {vectorizer_size:.2f} KB")
    else:
        print("\n❌ Error: Files were not created properly")

if __name__ == "__main__":
    create_model_files()
    print("\n" + "="*60)
    print("You can now run: python app.py")
    print("="*60)