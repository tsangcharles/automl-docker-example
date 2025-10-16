import pandas as pd
import pickle
import os
import h2o
from h2o.automl import H2OAutoML
from kaggle.api.kaggle_api_extended import KaggleApi

def load_dataset():
    """Download and load the Titanic dataset"""
    print("Downloading Titanic dataset from Kaggle...")
    
    # Initialize Kaggle API (no authentication required for public datasets)
    api = KaggleApi()
    api.authenticate()
    
    # Download dataset
    dataset_path = '/app/data'
    os.makedirs(dataset_path, exist_ok=True)
    
    print("Downloading dataset files...")
    api.dataset_download_files('yasserh/titanic-dataset', path=dataset_path, unzip=True)
    print(f"Path to dataset files: {dataset_path}")
    
    # Find the CSV file in the downloaded path
    csv_files = [f for f in os.listdir(dataset_path) if f.endswith('.csv')]
    if not csv_files:
        raise FileNotFoundError("No CSV file found in the downloaded dataset")
    
    # Load the first CSV file (usually Titanic.csv)
    data_path = os.path.join(dataset_path, csv_files[0])
    df = pd.read_csv(data_path)
    print(f"Loaded dataset from: {data_path}")
    print(f"Dataset shape: {df.shape}")
    
    return df

def preprocess_data(df):
    """Preprocess the Titanic dataset"""
    # Select relevant columns
    features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']
    target = 'Survived'
    
    # Create a copy with selected columns
    df_clean = df[features + [target]].copy()
    
    print(f"\nOriginal dataset shape: {df_clean.shape}")
    print(f"Missing values:\n{df_clean.isnull().sum()}")
    
    # H2O AutoML can handle missing values automatically, but we'll do basic cleaning
    # Fill missing values for Age and Fare
    df_clean['Age'].fillna(df_clean['Age'].median(), inplace=True)
    df_clean['Fare'].fillna(df_clean['Fare'].median(), inplace=True)
    
    # Drop any remaining rows with missing values
    df_clean.dropna(inplace=True)
    
    print(f"\nDataset shape after cleaning: {df_clean.shape}")
    
    # Keep Sex as categorical - H2O will handle encoding automatically
    # Convert Survived to factor/categorical for classification
    df_clean['Survived'] = df_clean['Survived'].astype(str)
    
    # Save the sex mapping for API use
    sex_mapping = {'male': 0, 'female': 1}
    with open('/app/models/sex_mapping.pkl', 'wb') as f:
        pickle.dump(sex_mapping, f)
    print("Sex mapping saved")
    
    return df_clean

def train_model(df):
    """Train models using H2O AutoML"""
    # Initialize H2O
    print("\nInitializing H2O...")
    h2o.init()
    
    # Convert pandas dataframe to H2O frame
    print("Converting data to H2O frame...")
    h2o_df = h2o.H2OFrame(df)
    
    # Convert target to factor (categorical) for classification
    h2o_df['Survived'] = h2o_df['Survived'].asfactor()
    
    # Convert Sex to factor as well
    h2o_df['Sex'] = h2o_df['Sex'].asfactor()
    
    # Split into train and test sets
    train, test = h2o_df.split_frame(ratios=[0.8], seed=42)
    
    print(f"\nTraining set size: {train.nrows}")
    print(f"Test set size: {test.nrows}")
    
    # Define features and target
    target = 'Survived'
    features = [col for col in h2o_df.columns if col != target]
    
    # Train H2O AutoML
    print("\n" + "="*60)
    print("Starting H2O AutoML Training...")
    print("="*60)
    print("H2O AutoML will automatically:")
    print("  - Try multiple algorithms (GBM, RF, GLM, XGBoost, Deep Learning, etc.)")
    print("  - Perform hyperparameter tuning")
    print("  - Create stacked ensemble models")
    print("  - Select the best model based on performance")
    print("="*60 + "\n")
    
    aml = H2OAutoML(
        max_models=20,              # Maximum number of models to train
        max_runtime_secs=300,       # 5 minutes max (adjust as needed)
        seed=42,
        balance_classes=True,       # Handle class imbalance
        sort_metric="AUC"          # Optimize for AUC
    )
    
    aml.train(x=features, y=target, training_frame=train)
    
    # Get the best model
    leader = aml.leader
    
    print("\n" + "="*60)
    print("H2O AutoML Training Complete!")
    print("="*60)
    print(f"\nBest Model: {leader.model_id}")
    print(f"Algorithm: {leader.algo}")
    
    # Evaluate on test set
    print("\nModel Performance on Test Set:")
    perf = leader.model_performance(test)
    print(perf)
    
    # Show leaderboard
    print("\n" + "="*60)
    print("AutoML Leaderboard (Top 10 Models):")
    print("="*60)
    lb = aml.leaderboard
    print(lb.head(10))
    
    # Variable importance
    print("\n" + "="*60)
    print("Variable Importance:")
    print("="*60)
    varimp = leader.varimp(use_pandas=True)
    if varimp is not None:
        print(varimp.head(10))
    
    return aml, leader

def save_model(aml, leader):
    """Save the trained H2O model"""
    # Save the best model in H2O's native format
    model_path = h2o.save_model(model=leader, path='/app/models', force=True)
    print(f"\nBest model saved to: {model_path}")
    
    # Save the AutoML leaderboard for reference
    leaderboard_path = '/app/models/leaderboard.csv'
    aml.leaderboard.as_data_frame().to_csv(leaderboard_path, index=False)
    print(f"Leaderboard saved to: {leaderboard_path}")
    
    # Save model metadata
    metadata = {
        'model_id': leader.model_id,
        'algorithm': leader.algo,
        'model_path': model_path
    }
    with open('/app/models/model_metadata.pkl', 'wb') as f:
        pickle.dump(metadata, f)
    print("Model metadata saved")
    
    return model_path

def main():
    """Main training pipeline"""
    print("=" * 60)
    print("TITANIC SURVIVAL PREDICTION - H2O AutoML")
    print("=" * 60)
    
    # Create models directory if it doesn't exist
    os.makedirs('/app/models', exist_ok=True)
    
    try:
        # Load dataset
        df = load_dataset()
        
        # Preprocess data
        df_clean = preprocess_data(df)
        
        # Train model with H2O AutoML
        aml, leader = train_model(df_clean)
        
        # Save model
        save_model(aml, leader)
        
        print("\n" + "=" * 60)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        
    finally:
        # Shutdown H2O cluster
        print("\nShutting down H2O cluster...")
        h2o.cluster().shutdown()

if __name__ == "__main__":
    main()

