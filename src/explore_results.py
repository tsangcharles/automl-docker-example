"""
Demo script to show H2O AutoML capabilities
Run this after training to explore the results
"""

import h2o
import pandas as pd
import pickle

def main():
    print("=" * 70)
    print("H2O AUTOML - MODEL EXPLORATION DEMO")
    print("=" * 70)
    
    # Initialize H2O
    print("\nInitializing H2O...")
    h2o.init()
    
    # Load model metadata
    print("\nLoading model metadata...")
    with open('/app/models/model_metadata.pkl', 'rb') as f:
        metadata = pickle.load(f)
    
    print(f"\nBest Model ID: {metadata['model_id']}")
    print(f"Algorithm: {metadata['algorithm']}")
    
    # Load the best model
    print("\nLoading best model...")
    model = h2o.load_model(metadata['model_path'])
    
    # Load and display leaderboard
    print("\n" + "=" * 70)
    print("AUTOML LEADERBOARD - All Trained Models")
    print("=" * 70)
    leaderboard_df = pd.read_csv('/app/models/leaderboard.csv')
    print(leaderboard_df.to_string(index=False))
    
    # Show variable importance
    print("\n" + "=" * 70)
    print("VARIABLE IMPORTANCE - What Matters Most?")
    print("=" * 70)
    varimp = model.varimp(use_pandas=True)
    if varimp is not None:
        print(varimp.to_string(index=False))
    else:
        print("Variable importance not available for this model type")
    
    # Make some example predictions
    print("\n" + "=" * 70)
    print("EXAMPLE PREDICTIONS")
    print("=" * 70)
    
    examples = [
        {
            'name': 'Rich Woman (1st Class)',
            'Pclass': 1, 'Sex': 'female', 'Age': 28, 
            'SibSp': 0, 'Parch': 0, 'Fare': 100.0
        },
        {
            'name': 'Poor Man (3rd Class)',
            'Pclass': 3, 'Sex': 'male', 'Age': 22, 
            'SibSp': 1, 'Parch': 0, 'Fare': 7.25
        },
        {
            'name': 'Child with Family',
            'Pclass': 2, 'Sex': 'female', 'Age': 5, 
            'SibSp': 1, 'Parch': 2, 'Fare': 30.0
        },
        {
            'name': 'Elderly Man',
            'Pclass': 1, 'Sex': 'male', 'Age': 65, 
            'SibSp': 0, 'Parch': 0, 'Fare': 80.0
        }
    ]
    
    for example in examples:
        name = example.pop('name')
        df = pd.DataFrame([example])
        h2o_frame = h2o.H2OFrame(df)
        h2o_frame['Sex'] = h2o_frame['Sex'].asfactor()
        
        pred = model.predict(h2o_frame)
        pred_df = pred.as_data_frame()
        
        survival = "SURVIVED" if int(pred_df['predict'][0]) == 1 else "DID NOT SURVIVE"
        probability = float(pred_df['p1'][0]) * 100
        
        print(f"\n{name}:")
        print(f"  Pclass={example['Pclass']}, Sex={example['Sex']}, Age={example['Age']}, "
              f"SibSp={example['SibSp']}, Parch={example['Parch']}, Fare={example['Fare']}")
        print(f"  Prediction: {survival}")
        print(f"  Survival Probability: {probability:.1f}%")
    
    # Compare top 3 models
    print("\n" + "=" * 70)
    print("TOP 3 MODELS COMPARISON")
    print("=" * 70)
    
    top_3 = leaderboard_df.head(3)
    print("\nPerformance Metrics:")
    print(top_3[['model_id', 'auc', 'logloss']].to_string(index=False))
    
    print("\n" + "=" * 70)
    print("Key Takeaways:")
    print("=" * 70)
    print("1. Stacked Ensembles often win by combining multiple models")
    print("2. Variable importance shows Sex and Pclass are most predictive")
    print("3. Different passengers have vastly different survival probabilities")
    print("4. H2O AutoML saved you hours of manual model tuning!")
    print("=" * 70)
    
    # Shutdown H2O
    print("\nShutting down H2O...")
    h2o.cluster().shutdown()

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}")
        print("\nMake sure you've trained the model first with: docker compose up train")
