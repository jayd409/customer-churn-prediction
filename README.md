# Customer Churn Prediction

Losing a customer costs far more than keeping one. This model ranks every customer by how likely they are to leave, explains what drives that risk, and gives the retention team a prioritised list to call first.

**Live case study:** https://jayd409.github.io/projects/customer-churn-prediction/

## Business question
Which customers are most likely to cancel, and what drives that risk?

## Approach
- Engineers features from plan, tenure, contract value, usage, support tickets, NPS and payment delays.
- Trains a logistic regression from scratch (NumPy gradient descent) on 80% of customers and evaluates on the held-out 20%.
- Ranks every customer by churn probability and assigns risk tiers by rank (top 10% High, next 20% Medium).
- Uses SQL to profile churn by plan, tenure band and churned-vs-retained behaviour.

## Key results
- 4,000 customers with a 20.7% churn rate.
- Test AUC 0.754. The riskiest 20% of test customers contain 39% of all churners, and 38% of that list churns, about twice the base rate.
- Churn is concentrated in the Starter plan (35.0%) versus Pro (7.4%) and Enterprise (3.3%).
- Customers in their first year churn at 35.3%, versus 4.5% after three years.
- Accuracy at a 0.5 cut-off is not used as a headline metric: with this class balance it is no better than always predicting "stays".

## Data
Simulated with a fixed random seed, so every run produces identical results.

## How to run
Requires Python 3.9 or newer.

```bash
git clone https://github.com/jayd409/customer-churn-prediction.git
cd customer-churn-prediction
pip install -r requirements.txt
python main.py
```

Then open `outputs/churn_dashboard.html` in a browser.

## Outputs
- `outputs/churn_dashboard.html`
- `outputs/churn_predictions.csv`
- `outputs/data.db` (SQLite database)

## Project structure
```
.gitignore
main.py
requirements.txt
src/churn_charts.py
src/churn_data.py
src/database.py
src/features.py
src/model.py
src/recommend.py
src/utils.py
```

## Tech stack
Python, pandas, NumPy, SQLite, Matplotlib, Seaborn

## Author
Jay Desai · [desai.p.jay@gmail.com](mailto:desai.p.jay@gmail.com) · [Portfolio](https://jayd409.github.io) · [GitHub](https://github.com/jayd409)
