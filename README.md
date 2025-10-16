# Titanic Survival Prediction - H2O AutoML Demo

A complete **AutoML demo** that uses **H2O AutoML** to automatically train and compare multiple machine learning models on the Titanic dataset, then deploys the best model as a REST API using FastAPI and Docker.

## 🎯 Project Overview

This project demonstrates:
1. **AutoML Training**: Uses H2O AutoML to automatically train 20+ models including GBM, Random Forest, XGBoost, Deep Learning, and Stacked Ensembles
2. **Model Selection**: Automatically selects the best performing model based on AUC
3. **Deployment**: Serves the trained model via a FastAPI REST API
4. **Containerization**: Everything runs in Docker containers

Perfect for teaching students about automated machine learning!

## 📁 Project Structure

```
auto-ml-demo/
├── src/
│   ├── train.py          # H2O AutoML training script
│   └── api.py            # FastAPI application with H2O
├── Dockerfile.train      # Docker image for training
├── Dockerfile.api        # Docker image for API
├── docker-compose.yml    # Orchestration configuration
├── requirements.txt      # Python dependencies (includes h2o)
├── H2O_AutoML_Guide.md   # Comprehensive guide for students
└── README.md
```

## 🚀 Quick Start

### Prerequisites

- Docker and Docker Compose installed
- Internet connection (to download dataset from Kaggle)
- Kaggle API credentials (free Kaggle account required)

### Step 1: Set Up Kaggle API Credentials

1. Create a free account at [kaggle.com](https://www.kaggle.com)
2. Go to your account settings: https://www.kaggle.com/settings
3. Scroll down to the "API" section
4. Click "Create New API Token" - this downloads `kaggle.json`
5. Place the `kaggle.json` file in this project's root directory

**Important**: The `kaggle.json` file contains your credentials. Do NOT commit it to git (it's already in `.gitignore`).

**Note**: A `kaggle.json.template` file is provided as a reference for the expected format.

### Step 2: Run the Demo

Simply run:

```bash
docker compose up
```

This single command will:
1. Build both Docker images (training and API)
2. Download the Titanic dataset from Kaggle
3. **Run H2O AutoML** to automatically train 20+ models
4. **Create a model leaderboard** ranking all models by performance
5. Save the best model
6. Start the FastAPI server with the trained model

The API will be available at `http://localhost:8000`

### Watch the AutoML Magic! 🪄

During training, you'll see:
- Multiple algorithms being trained (GBM, Random Forest, XGBoost, Deep Learning, etc.)
- A leaderboard showing which models perform best
- Automatic hyperparameter tuning in action
- Variable importance rankings
- The winning model being selected

## 📊 H2O AutoML Details

### What Makes This Special?

Unlike traditional ML where you pick one algorithm, **H2O AutoML**:
- 🤖 **Tries multiple algorithms automatically**: GBM, Random Forest, XGBoost, GLM, Deep Learning
- ⚙️ **Tunes hyperparameters automatically**: No manual grid search needed
- 🏆 **Creates ensemble models**: Combines best models for better performance
- 📊 **Provides a leaderboard**: Shows all models ranked by AUC
- 🎯 **Selects the best model**: Based on your chosen metric

### Features Used
- **Pclass**: Passenger class (1st, 2nd, 3rd)
- **Sex**: Gender (male/female)
- **Age**: Age in years
- **SibSp**: Number of siblings/spouses aboard
- **Parch**: Number of parents/children aboard
- **Fare**: Passenger fare

### Target Variable
- **Survived**: 0 = Did not survive, 1 = Survived

### H2O AutoML Configuration
- **max_models**: 20 (trains up to 20 different models)
- **max_runtime_secs**: 300 (5 minutes training time limit)
- **sort_metric**: AUC (optimize for Area Under ROC Curve)
- **balance_classes**: True (handles class imbalance)

### Typical Winning Models
- Stacked Ensemble (combines multiple models)
- Gradient Boosting Machine (GBM)
- XGBoost

See `H2O_AutoML_Guide.md` for detailed explanations!

## 🔌 API Usage

### Interactive Documentation

Visit `http://localhost:8000/docs` for interactive Swagger UI documentation.

### Endpoints

#### 1. Health Check
```bash
curl http://localhost:8000/health
```

#### 2. Single Prediction
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "pclass": 3,
    "sex": "male",
    "age": 22.0,
    "sibsp": 1,
    "parch": 0,
    "fare": 7.25
  }'
```

Example response:
```json
{
  "survived": 0,
  "probability": 0.23,
  "prediction_text": "Did not survive"
}
```

#### 3. Batch Prediction
```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '[
    {
      "pclass": 1,
      "sex": "female",
      "age": 28.0,
      "sibsp": 0,
      "parch": 0,
      "fare": 100.0
    },
    {
      "pclass": 3,
      "sex": "male",
      "age": 22.0,
      "sibsp": 1,
      "parch": 0,
      "fare": 7.25
    }
  ]'
```

## 🧪 Example Predictions

### High Survival Probability
First-class female passenger:
```json
{
  "pclass": 1,
  "sex": "female",
  "age": 28,
  "sibsp": 0,
  "parch": 0,
  "fare": 100.0
}
```

### Low Survival Probability
Third-class male passenger:
```json
{
  "pclass": 3,
  "sex": "male",
  "age": 22,
  "sibsp": 1,
  "parch": 0,
  "fare": 7.25
}
```

## 🛠️ Development

### View Training Logs
```bash
docker compose logs train
```

### View API Logs
```bash
docker compose logs api
```

### Rebuild Everything
```bash
docker compose down -v
docker compose up --build
```

### Stop Services
```bash
docker compose down
```

## 📚 Teaching Notes

This demo is ideal for teaching:

1. **Automated Machine Learning (AutoML)**
   - Understanding AutoML vs. traditional ML
   - How algorithm selection works automatically
   - Hyperparameter tuning without manual intervention
   - Model ensembling strategies
   - Interpreting model leaderboards

2. **Machine Learning Pipeline**
   - Data loading and preprocessing
   - Handling categorical variables (H2O does this automatically!)
   - Model training and evaluation
   - Model serialization and deployment

3. **API Development**
   - RESTful API design
   - Input validation with Pydantic
   - Error handling
   - API documentation with FastAPI

4. **DevOps & Docker**
   - Multi-stage containerization
   - Service orchestration with Docker Compose
   - Volume management for model persistence
   - Service dependencies

5. **H2O Specific Concepts**
   - H2O cluster initialization
   - Converting between pandas and H2O frames
   - Loading and serving H2O models
   - Understanding variable importance

### 📖 Student Guide Available!

Check out **`H2O_AutoML_Guide.md`** for:
- Detailed explanations of H2O AutoML concepts
- Discussion questions for students
- Hands-on exercises
- Comparison with traditional ML approaches
- Best practices for production use

## 🔍 Understanding the Workflow

1. **Training Container** (`train` service):
   - Downloads Titanic dataset from Kaggle
   - Preprocesses data (handles missing values)
   - **Initializes H2O cluster**
   - **Runs H2O AutoML** to train 20+ models
   - **Generates leaderboard** of all models
   - Saves the best model (leader) to shared volume
   - Exports model metadata and leaderboard

2. **API Container** (`api` service):
   - Waits for training to complete
   - **Initializes H2O cluster**
   - Loads trained H2O model from shared volume
   - Starts FastAPI server
   - Serves predictions via REST API

3. **Shared Volume**:
   - Docker volume `models` persists trained model
   - Stores H2O model files (not pickle format)
   - Shared between training and API containers

## 📦 Dataset Source

The Titanic dataset is automatically downloaded from Kaggle:
- **Source**: https://www.kaggle.com/datasets/yasserh/titanic-dataset
- **Method**: Official Kaggle API Python package
- **Authentication**: Requires free Kaggle account and API token

## 💡 Tips for Students

1. **Experiment with AutoML Parameters**:
   - Increase `max_models` to 50 and see if performance improves
   - Change `max_runtime_secs` to see time vs. performance tradeoff
   - Try different `sort_metric` values (logloss, mean_per_class_error)

2. **Explore the Leaderboard**:
   - Look at `models/leaderboard.csv` after training
   - Compare different model types (GBM vs. XGBoost vs. DL)
   - Understand why ensembles often win

3. **Feature Engineering**:
   - Add new features (e.g., FamilySize = SibSp + Parch + 1)
   - See if AutoML finds them useful
   - Check variable importance rankings

4. **Model Deployment**:
   - Extract different models from the leaderboard
   - Compare inference speed vs. accuracy
   - Implement A/B testing between models

5. **Advanced Concepts**:
   - Learn about stacked ensembles
   - Explore cross-validation in AutoML
   - Understand hyperparameter search spaces

## 🐛 Troubleshooting

**Issue**: `FileNotFoundError: kaggle.json`
- **Solution**: Make sure you've downloaded your `kaggle.json` file from Kaggle and placed it in the project root directory. See "Step 1: Set Up Kaggle API Credentials" above.

**Issue**: API returns 503 "Model not loaded"
- **Solution**: Ensure training completed successfully. Check logs with `docker compose logs train`

**Issue**: Dataset download fails or "401 Unauthorized"
- **Solution**: Verify your `kaggle.json` file is valid. Try re-downloading it from https://www.kaggle.com/settings

**Issue**: Port 8000 already in use
- **Solution**: Stop other services using port 8000 or modify the port in `docker-compose.yml`

## 📝 License

This is an educational demo for teaching purposes.

## 🙏 Acknowledgments

- Titanic dataset from Kaggle
- H2O.ai for the amazing AutoML framework
- FastAPI framework
- Docker for containerization

