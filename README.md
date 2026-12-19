# E-Commerce Customer Purchase Prediction

This is my Sapphire IQ ML internship project. The company is ShopSmart, and the task is to predict whether a customer will buy (1) or not (0) using Logistic Regression in Python.

## What I did

ShopSmart wants to know which visitors are likely to buy, so it can put its marketing effort in the right place. I worked with 10,000 customer records, cleaned them, trained a Logistic Regression model, and checked it on data it had never seen. Then I looked at the model's weights to see which behaviours go along with buying.

## The data

- 10,000 rows and 19 columns, with no duplicates.
- `Customer_ID` is just a label, so I dropped it.
- 64.8% of customers bought (6,480) and 35.2% didn't (3,520). That matters because a model that says "yes" for everyone is already 64.8% accurate. So 64.8% is the number I had to beat, not 50%.
- 11 columns had missing values, about 1.5-3.3% each. Customers with missing values bought at roughly the average rate, so filling the gaps shouldn't distort the results.

## What I found while exploring

- **Cart_Items is the clearest clue.** The purchase rate goes from 49.6% with 0 items up to 93.4% with 5 items. I ignored the 6- and 7-item groups because they only have 37 and 7 customers.
- **Membership:** Premium 72.1%, Regular 66.1%, New 61.0%.
- **Email traffic** converts better (70.1%) than the other sources (63-65%).
- **Age, Gender and Payment_Method** show almost no difference. The average age of buyers and non-buyers is 34.12 vs 34.14.
- Buyers have bigger carts on average (about 2,065 vs 1,630 INR). The medians are closer (1,567 vs 1,205), so a few huge carts exaggerate the gap. I also can't say bigger carts cause buying. People who already intend to buy may simply fill bigger carts.

Overall, the signal in this dataset is modest, and I didn't want to pretend otherwise.

## Odd things in the data

I noted these but didn't quietly change them:

- 2,105 rows have a cart value but 0 cart items. One of the two columns must be wrong, and the data can't tell me which, so I kept both.
- 1,339 rows have fewer pages viewed than products viewed.
- 11 rows have a discount of 90% or more, which looks like a typing error.
- 49.6% of customers with an empty cart still bought.
- A few extreme values (cart value above 15,000, over 150 days since the last visit, sessions over 100 minutes) turned out to buy at about the normal rate. I treated them as rare odd records, not a special type of customer.

## How I prepared the data

1. I split the data first: a stratified 80/20 split with `random_state=42`, giving 8,000 training rows and 2,000 test rows. Both keep the 64.8% purchase rate. The brief doesn't say how to split, so 80/20 was my own choice.
2. Everything after that was learned from the training rows only, so the test set stayed unseen:
   - Numbers: fill gaps with the median, cap at the 99th percentile, then scale.
   - Categories: fill gaps with the most common value, then one-hot encode.
3. I capped extreme values instead of deleting them, so no customers were lost.
4. **Assumption:** `Customer_Rating` might be recorded after the purchase, which would be leakage. Its link to buying is weak (0.04), so I kept it and mention the assumption here.

## Results on the test set

| Metric | Value |
|---|---|
| Accuracy | 0.705 |
| Precision | 0.728 |
| Recall | 0.870 |
| F1 | 0.792 |
| ROC-AUC | 0.739 |

| | Predicted no | Predicted yes |
|---|---|---|
| Actual no | 282 | 422 |
| Actual yes | 169 | 1,127 |
![ROC curve](Screenshot%202026-12-19%20200918.png)

![Confusion matrix](Screenshot%202026-12-19%20200928.png)
What I take from this:

- The model beats the "always yes" baseline (64.8%) by about 5.7 points. That is a real improvement, but a small one.
- It catches 87% of buyers, but it only spots 40% of non-buyers (282 of 704), because it says "purchase" for most customers at the default 0.5 cut-off.
- The ranking is more useful than the accuracy. When I grouped test customers by predicted probability, the real purchase rate rose steadily:

| Predicted probability | Customers | Actual purchase rate |
|---|---|---|
| Below 0.4 | 215 | 27.0% |
| 0.4-0.6 | 562 | 50.9% |
| 0.6-0.8 | 736 | 71.2% |
| Above 0.8 | 487 | 87.9% |

- A score near 95% would have made me suspect leakage. Mine is nowhere near that, which is what I expected for data with this much noise.

## Trying it on new customers

I made up three customers to check that the pipeline works on fresh data:

| Customer | Cart_Items | Membership | Traffic source | P(purchase) | Prediction |
|---|---|---|---|---|---|
| 1 | 4 | Premium | Email | 0.990 | 1 |
| 2 | 0 | New | Paid Ads | 0.049 | 0 |
| 3 | 1 | Regular | Organic | 0.564 | 1 |

Customer 3 had missing values, and the pipeline filled them without problems. These customers are invented, so they only show that the code runs, not how good the model is. Customers 1 and 2 get extreme probabilities because many of their inputs point the same way at once. For customer 2, seven features each push the score down, mostly Cart_Items, Cart_Value_INR and Days_Since_Last_Visit.

## What the model links to buying

The weights are per standard deviation for numbers, and per category for the one-hot columns.

- **More likely to buy:** Cart_Items (odds ratio 1.83), Cart_Value_INR (1.52), Premium members (1.48), Email traffic (1.38), longer sessions (1.32), more pages and products viewed (about 1.3), more previous orders (1.24).
- **Less likely to buy:** more days since the last visit (0.81), New members (0.86), more returns last year (0.89).
- **Roughly zero:** Age, Gender and Payment_Method.

Cart_Items and Cart_Value_INR move together, so they share credit and neither number should be read too strictly. These are links in this dataset, not proof of cause and effect.

## What I'd recommend to ShopSmart

1. Rank customers by predicted probability. The top two groups (1,223 test customers) bought about 78% of the time, compared with about 44% for the bottom two.
2. Send cart reminders to people who have items in their cart, since cart size is the strongest signal.
3. Try win-back messages for customers who haven't visited in a while.
4. Give New members a reason to make their first purchase, and keep the email channel healthy.
5. Don't target by age, gender or payment method, because the data shows almost no effect.

Any campaign should be tried as a small experiment first, since the model shows patterns and not causes.

## Limitations

- The signal is modest (ROC-AUC 0.739).
- At the default threshold the model labels most non-buyers as buyers.
- The cart columns contradict each other in 2,105 rows, and there are the other oddities listed above.
- I didn't tune the model or the threshold, so there is room to improve it.

## How to run it

- Python 3.14 with pandas, numpy, matplotlib, seaborn and scikit-learn.
- [ ] Repo contents: notebook `[ ]`, the original dataset `Ecommerce_Purchase_Prediction_DataSet.csv`, screenshots `[ ]`.
- Put the CSV next to the notebook and load it with `pd.read_csv("Ecommerce_Purchase_Prediction_DataSet.csv")` instead of my `C:\Users\...` path.
- Run the cells from top to bottom.
