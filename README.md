# Fixed vs. CPI-linked vs. Prime: which loan is cheaper?

**English summary.** Israeli banks offer loans in several tracks (Prime-based variable, CPI-linked
fixed, fixed non-linked) whose costs depend on future inflation and Bank of Israel rates. This
project compares them for a real offer's structure (75,000 ₪, 7 years). It uses break-even
analysis, five statistical inflation models plus a Quantile LSTM in a rolling out-of-sample
contest, a 10,000-path Monte Carlo of inflation *and* policy rates, and a mean-CVaR linear program
for the optimal loan mix. Main notebook: [`notebooks/loan_inflation_analysis.ipynb`](notebooks/loan_inflation_analysis.ipynb).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eli39603/loan-inflation-project/blob/main/notebooks/loan_inflation_analysis.ipynb)

---

## השאלה

כשהולכים לבנק לקחת הלוואה, מציעים כמה מסלולים, וקשה מאוד להשוות ביניהם, כי העלות תלויה
בדברים שאף אחד לא יודע מראש: כמה יעלה המדד, ומה תהיה ריבית בנק ישראל.
הפרויקט הופך את ההשוואה הזו למספרים.

**ההלוואה** (המבנה לקוח מהצעה אמיתית של בנק ישראלי, עם הריביות של דצמבר 2026): 75,000 ₪ ל-7 שנים בשיטת שפיצר.

| מסלול | ריבית | מה לא ידוע מראש |
|---|---|---|
| פריים + 0 | משתנה (היום 4.75%) | ריבית בנק ישראל |
| פריים − 0.5 | משתנה (היום 4.25%) | ריבית בנק ישראל |
| קבוע צמוד מדד | 0.2% ריאלית | המדד |
| קבוע לא צמוד | משתנה הבדיקה: מאיזו ריבית הוא משתלם? | – |

## השיטה

| שלב | מה עשינו |
|---|---|
| 1. נתונים | מדד המחירים לצרכן (API של הלמ"ס) וריבית בנק ישראל (API של בנק ישראל), 1994–2026 |
| 2. אינפלציית איזון | האינפלציה שבה שני מסלולים עולים בדיוק אותו דבר |
| 3. מודלים סטטיסטיים | ARIMA, AR-GARCH, Regime-Switching (המילטון), VAR, וכלל ריבית שמחבר בין הריבית לאינפלציה |
| 4. רשת נוירונים | Quantile LSTM (PyTorch) ומבחן הוגן: חיזוי מתגלגל על 2015–2026, בלי לראות את העתיד |
| 5. מונטה קרלו | 10,000 עתידים של אינפלציה וריבית יחד, ומחיר כל מסלול בכל אחד מהם |
| 6. אופטימיזציה | התמהיל הזול ביותר לכל רמת סיכון (CVaR), שנפתר כבעיית תכנון ליניארי |

## הממצאים העיקריים

![history](figures/01_history.png)

- **בוחרים קבועה רק אם היא כמעט זהה לאינפלציה הצפויה.** קבועה ב-r% מנצחת את הצמודה ב-0.2% רק אם האינפלציה הממוצעת תהיה מעל r פחות 0.1% בערך.
  אם האינפלציה תהיה 2%, הריבית הקבועה צריכה להיות מתחת ל-2.19%.

![threshold](figures/07_fixed_threshold.png)

- **ARIMA ניצח את רשת הנוירונים.** במבחן על נתונים שהמודלים לא ראו, ARIMA היה הכי מדויק גם ל-12 חודשים וגם ל-36 חודשים. ה-LSTM היה אחרון ל-12 חודשים, כי כ-250 חודשים של נתונים הם מעט מדי ללמידה עמוקה.

![backtest](figures/04_backtest.png)

- **התשובה תלויה בדרך שבה סופרים את העלות:**
  - **אם ההכנסה עולה עם המחירים** (עלות ריאלית): הצמודה ב-0.2% היא הכי זולה בממוצע (75.5 אלף מול 79.2 אלף בפריים − 0.5) וגם בלי סיכון ריאלי. פריים − 0.5 זולה יותר רק ב-14% מהעתידים.
  - **אם ההכנסה קבועה בשקלים** (עלות נומינלית): יש כאן פשרה. הצמודה זולה בכ-4.2 אלף ₪ בממוצע מקבועה ב-4%, אבל יקרה בכ-10.8 אלף ₪ ב-5% העתידים הגרועים. כל 10% שמעבירים מהצמודה לקבועה עולים כ-416 ₪ בממוצע וחוסכים כ-1,080 ₪ בתרחיש הגרוע.

![mix](figures/08_mix.png)

- **מסלולי הפריים אף פעם לא נבחרו לתמהיל הטוב ביותר** כשהייתה אפשרות לקבועה ב-4%.
- **המספר הקריטי הוא 0.2% הריאלית של הצמודה.** אם הריבית הריאלית שלה עולה מעל כ-1.6%, היתרון שלה על פריים − 0.5 נעלם.

**מגבלות:**
- מרווחי הביטחון של ARIMA רחבים מדי (מרווח של 80% הכיל את האמת ב-95% מהמקרים), ולכן הסיכון מוצג קצת גבוה מהמציאות.
- לא נלקחו בחשבון עמלות, קנסות על פירעון מוקדם, ופיגור של חודש בהצמדה למדד.

> זהו ניתוח לימודי, לא ייעוץ פיננסי.

## הרצה

- **ב-Colab:** לוחצים על הכפתור למעלה, וכל הנתונים נטענים מהריפו.
- **מקומית:**
  ```
  pip install -r requirements.txt
  jupyter notebook notebooks/loan_inflation_analysis.ipynb
  ```
- **עדכון נתונים:** מריצים `python -m src.data`, או משנים במחברת את `REFRESH_DATA = True`.

## מבנה

```
data/        CPI + BoI rate (monthly CSV)
src/         loans.py (cash flows, break-even) · models.py (ARIMA, GARCH, MS, VAR, rate rule)
             lstm.py (Quantile LSTM) · backtest.py · simulation.py (Monte Carlo) · optimize.py (mean-CVaR LP)
results/     cached back-test (backtest.csv)
figures/     charts used above
notebooks/   the full analysis
```
