# LendingClubModel

A personal investing system for LendingClub consumer loans, built 2016–2017: data ingestion, feature engineering, random-forest default and prepayment models, default/prepay curve estimation, and an after-tax IRR model used to select loans and place orders through the LendingClub API.

## Pipeline

1. **Data** — loan history plus macroeconomic covariates (BLS unemployment, FHFA house-price indices, Census income, HUD ZIP crosswalks), cached locally with fallbacks.
2. **Features** — loan attributes plus shrinkage-smoothed target-encoded categorical features (for example employer-title tokens), designed to limit overfitting.
3. **Models** — random forests for default and prepayment, evaluated out-of-sample by grade and term with decile calibration tables; per-tree prediction percentiles used as a deliberately conservative risk estimate.
4. **Curves** — empirical default and prepayment curves, smoothed (Savitzky–Golay) and interpolated/extrapolated across grades and terms.
5. **Selection** — expected cash flows run through an after-tax IRR model (accounting for LendingClub's 1% servicing fee) to rank loans; orders placed via the API.

## Notes

- Written in Python 2 in 2016–17 and no longer maintained. LendingClub's retail note platform has since closed, so the code is historical and kept as a record of the work.
- Credentials, account IDs, and personal paths were kept in a separate `personalized.py` module, which is gitignored and not part of this repo.

## Attribution

`session.py`, and the API order-flow code in `lclib.py`, are adapted from the open-source `lendingclub` Python wrapper for the LendingClub API. Everything else is my own work.
