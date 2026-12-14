# Ticket routing

## Cleaning

| index | original | clean |
| --- | --- | --- |
| 0 | I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed |
| 1 | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent |
| 2 | CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent |
| 3 | incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent |
| 4 | order delayed by almost an hour, nobody is updating me, thanks | order delayed by almost an hour nobody is updating me thanks |

Porter stemming merges variants without a dictionary, useful for short repeated
complaints. For example, delivery becomes deliveri, received becomes receiv and
promised becomes promis. Their word lemmas are delivery, receive and promise.
Only the sparse classifier removes English stop words and stems.

## Descriptive statistics on all tickets

| category | count |
| --- | --- |
| refund_status | 150 |
| wrong_or_missing_item | 150 |
| payment_failure | 150 |
| late_delivery | 150 |
| app_or_account | 150 |
| food_quality | 150 |

| matrix | shape | vocabulary | zero % |
| --- | --- | --- | --- |
| Counts | (900, 170) | 170 | 96.12549 |
| TF-IDF | (900, 170) | 170 | 96.12549 |

For T0545 the processed terms are promis refund come account disappoint.
The refund score is (1 / 5) × ln(900 / 129)
= 0.38851647. The five highest manual scores follow.
The classifier uses scikit-learn's smoothed and normalized TF-IDF fitted only on training tickets.

| term | score |
| --- | --- |
| come | 0.7167 |
| promis | 0.56268 |
| account | 0.52255 |
| disappoint | 0.50794 |
| refund | 0.38852 |

## Training

Both classifiers share a stratified 720/180 split with seed 42.
Frozen all-MiniLM-L6-v2 encodes lightly cleaned text into 384 dimensions.
The full-batch network uses 64 hidden units, ReLU and 20% dropout to reduce
dependence on specific template cues. Adam uses a learning rate of 0.01 with
cross-entropy on raw logits. Evaluation disables dropout and gradients.

| epoch | loss |
| --- | --- |
| 10 | 0.78496 |
| 20 | 0.18992 |
| 30 | 0.09055 |
| 40 | 0.03733 |
| 50 | 0.03158 |
| 60 | 0.02257 |
| 70 | 0.01921 |
| 80 | 0.01256 |
| 90 | 0.01119 |
| 100 | 0.00861 |

Loss fell from 0.78496 at epoch 10 to 0.00861 at epoch 100,
showing increasingly confident fits. Training accuracy of 100.00%
versus 98.33% on test suggests a small generalization gap, although
repeated templates can hide overfitting to synthetic language.

## TF-IDF

| index | precision | recall | F1 | count |
| --- | --- | --- | --- | --- |
| app_or_account | 0.90323 | 0.93333 | 0.91803 | 30 |
| food_quality | 1.0 | 0.93333 | 0.96552 | 30 |
| late_delivery | 0.93548 | 0.96667 | 0.95082 | 30 |
| payment_failure | 0.9375 | 1.0 | 0.96774 | 30 |
| refund_status | 1.0 | 0.9 | 0.94737 | 30 |
| wrong_or_missing_item | 0.93548 | 0.96667 | 0.95082 | 30 |

Rows are true categories and columns are predictions.

| index | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 28 | 0 | 1 | 1 | 0 | 0 |
| food_quality | 1 | 28 | 0 | 0 | 0 | 1 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 1 | 27 | 1 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 |

## MiniLM

| index | precision | recall | F1 | count |
| --- | --- | --- | --- | --- |
| app_or_account | 0.96667 | 0.96667 | 0.96667 | 30 |
| food_quality | 1.0 | 0.96667 | 0.98305 | 30 |
| late_delivery | 1.0 | 0.96667 | 0.98305 | 30 |
| payment_failure | 0.96774 | 1.0 | 0.98361 | 30 |
| refund_status | 0.96774 | 1.0 | 0.98361 | 30 |
| wrong_or_missing_item | 1.0 | 1.0 | 1.0 | 30 |

Rows are true categories and columns are predictions.

| index | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 29 | 0 | 0 | 1 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 0 | 0 | 0 | 0 | 30 | 0 |
| wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 |

## F1 comparison

| index | TF-IDF | MiniLM |
| --- | --- | --- |
| app_or_account | 0.91803 | 0.96667 |
| food_quality | 0.96552 | 0.98305 |
| late_delivery | 0.95082 | 0.98305 |
| payment_failure | 0.96774 | 0.98361 |
| refund_status | 0.94737 | 0.98361 |
| wrong_or_missing_item | 0.95082 | 1.0 |
| Macro-F1 | 0.95005 | 0.98333 |

Route with MiniLM for its higher macro-F1 across the six queues.
Using this test split to choose the router can overstate future performance.
All three neural errors had a second complaint. A follow-up asking which
issue to resolve first could help with these mixed tickets.

| ID | classifier | text | true | predicted | likely cause |
| --- | --- | --- | --- | --- | --- |
| T0646 | MiniLM | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | The longer refund clause outweighs cold and stale food. |
| T0091 | MiniLM | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | A blank screen in the second complaint suggests an app fault. |
| T0756 | MiniLM | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | app_or_account | payment_failure | Wallet and money dominate the address update problem. |
| T0596 | TF-IDF | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | Wrong item and forgotten side are specific packing cues. |
| T0547 | TF-IDF | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | Declined transaction and reduced balance suggest a failed payment. |
