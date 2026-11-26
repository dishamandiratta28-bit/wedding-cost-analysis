# Wedding Cost Analysis (Python + SQL)

**Business problem:** What drives the total cost of a wedding, and does the cost of an extra guest depend on the venue?

**Dataset:** `data/wedding_dataset.csv` (500 weddings, 22 columns)

## Contents
- `notebooks/Wedding_Cost_Analysis_Colab.ipynb` - full analysis with outputs (descriptive stats, EDA, charts, 2 regression models, comparison, SQL)
- `python/wedding_analysis.py` - the same Python code as a script
- `sql/queries.sql` - SQL queries
- `outputs/` - charts and text outputs

## Key results
- Model 1 (no interaction): R2 = 0.531, Adj R2 = 0.514
- Model 2 (with interaction): R2 = 0.572, Adj R2 = 0.548
- Premium venues (Resort, Heritage Palace, Beach) cost much more per extra guest.
