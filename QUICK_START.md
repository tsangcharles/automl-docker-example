# Quick Start Guide - H2O AutoML Demo

## For Students: Get Started in 5 Minutes! 🚀

### Step 1: Get Your Kaggle API Key

1. Sign up at [kaggle.com](https://www.kaggle.com) (it's free!)
2. Go to your [account settings](https://www.kaggle.com/settings)
3. Scroll to "API" section → Click "Create New API Token"
4. Save the downloaded `kaggle.json` file in this project folder

### Step 2: Run Everything

```bash
docker compose up --build
```

That's it! ☕ Grab coffee while AutoML does its magic (takes ~5-10 minutes).

### Step 3: Watch the Training

You'll see exciting output like:

```
Starting H2O AutoML Training...
H2O AutoML will automatically:
  - Try multiple algorithms (GBM, RF, GLM, XGBoost, Deep Learning, etc.)
  - Perform hyperparameter tuning
  - Create stacked ensemble models
  - Select the best model based on performance

AutoML progress: |████████████████████| 100%

Best Model: StackedEnsemble_BestOfFamily_1_AutoML
Algorithm: stackedensemble

AutoML Leaderboard (Top 10 Models):
                                     model_id       auc   logloss
0   StackedEnsemble_BestOfFamily_1_AutoML  0.872156  0.415623
1              GBM_grid_1_AutoML_model_3   0.869123  0.420145
2                    XGBoost_2_AutoML     0.865421  0.429876
...
```

### Step 4: Test the API

Open your browser: `http://localhost:8000/docs`

Try this example (3rd class male passenger):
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

Compare with this (1st class female passenger):
```json
{
  "pclass": 1,
  "sex": "female",
  "age": 28.0,
  "sibsp": 0,
  "parch": 0,
  "fare": 100.0
}
```

See the difference in survival probability! 📊

## Understanding What Happened

### Traditional ML (What You Might Know)
```python
# Pick ONE algorithm
model = RandomForestClassifier()

# Manually tune parameters
model.set_params(n_estimators=100, max_depth=10)

# Train
model.fit(X_train, y_train)

# Hope it's good! 🤞
```

### H2O AutoML (What Just Happened)
```python
# Try EVERYTHING automatically!
aml = H2OAutoML(max_models=20)
aml.train(x=features, y=target, training_frame=train)

# Get the best model
best_model = aml.leader  # Automatically selected! 🎉
```

## Key Concepts to Understand

### 1. The Leaderboard 🏆
After training, H2O ranks ALL models by performance:
- **Top model** = Best performer (usually a Stacked Ensemble)
- **AUC** = How well it distinguishes survivors from non-survivors (higher = better)
- **Logloss** = Prediction confidence (lower = better)

### 2. Stacked Ensembles 🎭
The winning model often combines multiple algorithms:
- Takes predictions from GBM, XGBoost, Random Forest, etc.
- Learns which to trust in different situations
- Usually beats any individual model

### 3. Variable Importance 📊
H2O shows which features matter most:
- **Sex** is usually #1 (women survived more)
- **Pclass** is often #2 (1st class survived more)
- **Age** and **Fare** also important

### 4. Automatic Everything ⚙️
H2O AutoML automatically:
- ✅ Handles categorical variables (no manual encoding!)
- ✅ Tries different algorithms
- ✅ Tunes hyperparameters
- ✅ Creates ensembles
- ✅ Validates with cross-validation
- ✅ Selects the best model

## Files to Explore

After training completes, check these files:

```
models/
├── leaderboard.csv              # All models ranked
├── StackedEnsemble_xxx/         # The winning model
├── model_metadata.pkl           # Model info
└── sex_mapping.pkl              # Categorical encoding
```

## Common Questions

**Q: Why did a Stacked Ensemble win?**
A: It combines strengths of multiple models. Like asking multiple experts vs. just one.

**Q: Can I use a different model from the leaderboard?**
A: Yes! They're all saved. Check `leaderboard.csv` and load any model ID you want.

**Q: How do I make it train longer/more models?**
A: Edit `src/train.py`:
```python
aml = H2OAutoML(
    max_models=50,        # Try more models
    max_runtime_secs=600  # Or allow more time (10 minutes)
)
```

**Q: What if I want to optimize for accuracy instead of AUC?**
A: Change the sort metric:
```python
aml = H2OAutoML(
    sort_metric="mean_per_class_error"  # For balanced accuracy
)
```

## Next Steps

1. **Read** `H2O_AutoML_Guide.md` for deep dive
2. **Experiment** with different features
3. **Compare** models from the leaderboard
4. **Deploy** your favorite model

## Troubleshooting

**"Java not found"**: The Docker images include Java. Rebuild:
```bash
docker compose down
docker compose up --build
```

**"Out of memory"**: Reduce models or time:
```python
H2OAutoML(max_models=10, max_runtime_secs=180)
```

**"Training too slow"**: This is normal! AutoML is trying many models. Go get coffee ☕

## Your Assignment Ideas 📝

1. **Compare Performance**: Train with max_models=5 vs max_models=20. What improves?
2. **Feature Engineering**: Add FamilySize feature. Does it help?
3. **Model Comparison**: Extract top 3 models and compare their predictions
4. **Parameter Tuning**: Try different sort_metric values. Which works best?
5. **Explainability**: Extract and visualize variable importance

---

**Have fun with AutoML!** 🎉 Remember: AutoML is a tool that helps you work faster, but understanding the algorithms is still important for being a great data scientist.
