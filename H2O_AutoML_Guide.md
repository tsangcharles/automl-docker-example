# H2O AutoML Guide for Students

## What is H2O AutoML?

H2O AutoML is an automated machine learning tool that automatically trains and tunes multiple machine learning models, then selects the best one. It's perfect for:
- Quickly prototyping ML solutions
- Comparing different algorithms automatically
- Learning about various ML techniques
- Creating production-ready models with minimal code

## Key Features Demonstrated in This Project

### 1. **Automatic Algorithm Selection**
H2O AutoML automatically trains multiple algorithms:
- **Gradient Boosting Machines (GBM)** - Tree-based ensemble method
- **Random Forests (RF)** - Another tree-based ensemble
- **Generalized Linear Models (GLM)** - Linear/logistic regression
- **XGBoost** - Extreme gradient boosting
- **Deep Learning** - Neural networks
- **Stacked Ensembles** - Combines predictions from multiple models

### 2. **Automatic Hyperparameter Tuning**
Each algorithm is trained with different hyperparameter configurations to find optimal settings automatically.

### 3. **Model Comparison via Leaderboard**
H2O AutoML creates a leaderboard showing all models ranked by performance (AUC, accuracy, etc.)

### 4. **No Manual Feature Engineering**
- Automatically handles categorical variables
- Can handle missing values
- Performs feature transformations internally

## Understanding the Code

### Training Script (`train.py`)

#### Key Parameters in `H2OAutoML`:

```python
aml = H2OAutoML(
    max_models=20,              # Train up to 20 models
    max_runtime_secs=300,       # Or stop after 5 minutes
    seed=42,                    # For reproducibility
    balance_classes=True,       # Handle imbalanced datasets
    sort_metric="AUC"          # Optimize for AUC score
)
```

**Teaching Points:**
- `max_models`: More models = better chance of finding optimal solution, but takes longer
- `max_runtime_secs`: Set time budget for training (useful in production)
- `balance_classes`: Important for datasets where one class is rare (e.g., fraud detection)
- `sort_metric`: Choose metric based on problem (AUC, logloss, accuracy, etc.)

#### The Leaderboard

After training, H2O AutoML provides a leaderboard:

```
model_id                                    auc      logloss    aucpr
StackedEnsemble_BestOfFamily_1_AutoML...   0.8723   0.4156     0.8456
GBM_grid_1_AutoML_20240101_123456_model_3  0.8691   0.4201     0.8421
XGBoost_2_AutoML_20240101_123456           0.8654   0.4298     0.8389
...
```

**Teaching Points:**
- Top model is usually a Stacked Ensemble (combines multiple models)
- Each row shows different model's performance
- Can export any model from the leaderboard for deployment

### API Integration (`api.py`)

#### H2O Model Loading

```python
# Initialize H2O cluster
h2o.init()

# Load saved model
model = h2o.load_model(model_path)

# Make predictions
predictions = model.predict(h2o_input)
```

**Teaching Points:**
- H2O runs as a cluster (even locally)
- Models are saved in H2O's binary format (not pickle)
- Need to convert pandas → H2O frame for predictions

## How to Use This Demo

### Step 1: Build the Docker Images

```bash
docker-compose build
```

### Step 2: Train the Model

```bash
docker-compose up train
```

**What to Show Students:**
1. Watch the console output showing:
   - Different models being trained
   - The leaderboard being built
   - Variable importance rankings
   - Performance metrics

2. Point out in the logs:
   - Which algorithms were tried
   - How long each took
   - Which one won (the "leader")

### Step 3: Start the API

```bash
docker-compose up api
```

### Step 4: Test Predictions

Visit: `http://localhost:8000/docs`

Try this sample passenger:
```json
{
  "pclass": 3,
  "sex": "male",
  "age": 22.0,
  "sibsp": 1,
  "parch": 0,
  "fare": 7.25
}
```

**Teaching Discussion Points:**
- How does changing features affect survival probability?
- Why might "Sex" be the most important feature?
- What does the probability value tell us vs. the binary prediction?

## Discussion Questions for Students

### Beginner Level:
1. Why do we need AutoML instead of just choosing one algorithm?
2. What does the leaderboard tell us about different models?
3. How does H2O handle categorical variables like "Sex"?

### Intermediate Level:
1. Why might a Stacked Ensemble perform better than individual models?
2. What trade-offs exist between `max_models` and `max_runtime_secs`?
3. When would you choose AUC vs. accuracy as your optimization metric?

### Advanced Level:
1. How does H2O's AutoML compare to other AutoML frameworks (Auto-sklearn, TPOT)?
2. What are the limitations of AutoML in production environments?
3. How would you customize H2O AutoML for a specific domain problem?

## Comparison: Traditional ML vs. AutoML

### Traditional Approach (sklearn):
```python
# Manual algorithm selection
model = RandomForestClassifier()

# Manual hyperparameter tuning
from sklearn.model_selection import GridSearchCV
params = {'n_estimators': [100, 200], 'max_depth': [10, 20]}
grid = GridSearchCV(model, params)

# Train just one algorithm
grid.fit(X_train, y_train)
```

### AutoML Approach (H2O):
```python
# Automatic everything!
aml = H2OAutoML(max_models=20, max_runtime_secs=300)
aml.train(x=features, y=target, training_frame=train)

# Get best model automatically
best_model = aml.leader
```

**Key Differences:**
- AutoML tries many algorithms vs. one
- AutoML tunes hyperparameters automatically
- AutoML creates ensembles automatically
- AutoML provides model explainability out-of-the-box

## Best Practices for Production

1. **Set Reasonable Time Limits**: Use `max_runtime_secs` to control training time
2. **Monitor the Leaderboard**: Check if training is converging or needs more time
3. **Export Multiple Models**: Keep top 3-5 models as backups
4. **Validate on Separate Test Set**: Don't trust the leaderboard alone
5. **Document the Winner**: Save which algorithm won and why

## Additional Resources

- H2O Documentation: https://docs.h2o.ai/
- H2O AutoML Guide: https://docs.h2o.ai/h2o/latest-stable/h2o-docs/automl.html
- H2O Python Module: https://docs.h2o.ai/h2o/latest-stable/h2o-py/docs/intro.html

## Exercises for Students

### Exercise 1: Parameter Tuning
Modify `max_models` and `max_runtime_secs` and observe:
- How does increasing `max_models` affect the leaderboard?
- What's the point of diminishing returns?

### Exercise 2: Metric Optimization
Change `sort_metric` to different values:
- `"logloss"` - for probability calibration
- `"mean_per_class_error"` - for balanced accuracy
- `"AUCPR"` - for imbalanced datasets

### Exercise 3: Feature Engineering
Add new features to the dataset:
- `FamilySize` = `SibSp + Parch + 1`
- `IsAlone` = 1 if `FamilySize == 1`, else 0
- `Title` extracted from passenger name

Does AutoML find these useful?

### Exercise 4: Model Interpretability
Extract and visualize:
- Variable importance from the leader model
- Partial dependence plots
- Individual prediction explanations (SHAP values if available)

## Troubleshooting

### Issue: H2O won't initialize
- Check if port 54321 is available
- Try: `h2o.init(port=54322)` to use different port

### Issue: Out of memory
- Reduce `max_models` parameter
- Use `max_runtime_secs` instead
- Increase Docker memory limit

### Issue: Models not improving
- May need more data
- Try different preprocessing
- Check for data leakage

---

**Remember**: AutoML is a powerful tool, but understanding the underlying algorithms is still crucial for becoming a good data scientist!
