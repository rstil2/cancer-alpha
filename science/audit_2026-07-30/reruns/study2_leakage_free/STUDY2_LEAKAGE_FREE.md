# Study 2 leakage-free evaluation

Champion by CV: **XGBoost**
Test BA: **0.9801**
Features: 4063 (train-only top-2000 expr + meth + mutations)
Shuffled-label BA: 0.1161

| Model | CV BA | Test BA |
|-------|------:|--------:|
| LightGBM | 0.9710±0.0058 | 0.9720 |
| XGBoost | 0.9750±0.0045 | 0.9801 |
| RandomForest | 0.9630±0.0051 | 0.9720 |
| LogisticRegression | 0.9700±0.0100 | 0.9882 |
