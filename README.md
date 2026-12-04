# Fixed vs. CPI-linked vs. Prime: which loan is cheaper?

> **Key result:** in 10,000 simulated 7-year futures, a 0.2% CPI-linked loan was cheaper (in real
> terms) than Prime − 0.5 in **86%** of them. A fixed-rate loan must be priced below **2.3%** to win
> even half the time. In a rolling out-of-sample test (2015–2026), a simple **ARIMA beat a Quantile
> LSTM** at forecasting Israeli inflation.

### 🧮 [Try the interactive calculator](https://eli39603.github.io/loan-inflation-project/?lang=en)
Enter your own amount, term and rates, and see how every track performs across 2,000 simulated futures.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eli39603/loan-inflation-project/blob/main/notebooks/loan_inflation_analysis.ipynb)
&nbsp; 🇮🇱 [Hebrew version](README.he.md)

## The problem

When an Israeli bank offers a loan, it usually offers several tracks whose costs depend on things
nobody knows in advance: future **inflation** (CPI-linked track) and future **Bank of Israel rates**
(Prime track). Comparing them by eye is close to impossible. This project turns the comparison into
numbers.

**The loan:** 75,000 ₪ over 7 years (84 monthly payments), Spitzer (annuity) amortisation.
The structure comes from a real offer by an Israeli bank.

| Track | Rate | Unknown in advance |
|---|---|---|
| Prime + 0 | variable (today 4.75%) | BoI rate |
| Prime − 0.5 | variable (today 4.25%) | BoI rate |
| Fixed, CPI-linked | 0.2% real | CPI |
| Fixed, non-linked | **test variable**: from which rate is it worth it? | – |

> ⚠️ **The CPI-linked rate (0.2% real) comes from an offer made about two years ago.** Prime rates
> were updated to December 2026. Since the conclusions depend heavily on this number, the notebook
> also reports the real rate at which the CPI-linked track loses its edge (≈ 1.6%).

## Method

| Step | What was done |
|---|---|
| 1. Data | Israeli CPI (Central Bureau of Statistics API) and BoI policy rate (Bank of Israel API), 1994–2026 |
| 2. Break-even | The constant inflation at which two tracks cost the same |
| 3. Statistical models | ARIMA, AR-GARCH, Markov Regime-Switching (Hamilton), VAR, plus a policy rule linking the rate to inflation |
| 4. Deep learning | Quantile LSTM (PyTorch, pinball loss) and a rolling out-of-sample contest on 2015–2026 |
| 5. Monte Carlo | 10,000 joint paths of inflation **and** BoI rate, with every track priced in each path |
| 6. Optimisation | Cheapest loan mix for each risk budget (CVaR95), solved as a linear program |

## Results

![history](figures/01_history.png)

**Break-even.** A fixed loan at r% beats the 0.2% CPI-linked loan only if average inflation exceeds
about r − 0.1%. At 2% inflation, a fixed rate must be below 2.19%.

**Forecasting contest.** ARIMA had the lowest pinball loss at both 12 and 36 months. The Quantile LSTM
ranked last at 12 months: about 250 training months are too few for deep learning to help.

![backtest](figures/04_backtest.png)

**Monte Carlo.** The answer depends on how the borrower counts the cost:
- **Real cost** (income rises with prices): the CPI-linked track is cheapest on average (75.5k vs
  79.2k ₪ for Prime − 0.5) and carries no real risk.
- **Nominal cost** (income fixed in shekels): it is a trade-off. CPI-linked is about 4.2k ₪ cheaper
  on average than fixed 4%, but about 10.8k ₪ worse in the worst 5% of futures.

![threshold](figures/07_fixed_threshold.png)

**Optimal mix.** In nominal terms, every efficient mix combines only CPI-linked and fixed. Prime was
never chosen. Each 10% moved from linked to fixed costs about 416 ₪ on average and saves about
1,080 ₪ in the worst case.

![mix](figures/08_mix.png)

**Limitations**
- ARIMA's prediction intervals are too wide (its 80% interval contained the truth 95% of the time),
  so the simulated risk is somewhat overstated.
- Bank fees, early-repayment penalties and the 1-month CPI indexation lag are not modelled.

> This is an analytical study, not financial advice.

## Run it

- **Colab:** click the badge above. The notebook clones this repo and installs what it needs.
- **Local:**
  ```
  pip install -r requirements.txt
  jupyter notebook notebooks/loan_inflation_analysis.ipynb
  ```
- **Tests:** `pytest`
- **Refresh data:** `python -m src.data`, or set `REFRESH_DATA = True` in the notebook.

## Structure

```
data/        CPI + BoI rate (monthly CSV)
src/         loans.py (cash flows, break-even) · models.py (ARIMA, GARCH, MS, VAR, rate rule)
             lstm.py (Quantile LSTM) · backtest.py · simulation.py (Monte Carlo) · optimize.py (mean-CVaR LP)
tests/       unit tests for the loan engine and the optimiser
results/     cached back-test (backtest.csv)
figures/     charts used above
notebooks/   the full analysis
docs/        interactive calculator (GitHub Pages) + scenarios.json from src/export_scenarios.py
```
