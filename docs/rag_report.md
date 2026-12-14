# Handbook retrieval

## Chunk boundaries

There are 12 policy sections and 15 consecutive 200-character slices.
The first three slices below split conditions from amounts and payment methods
from timelines. A slice can contain parts of two policies.

**F01**

    # Care Policy Handbook
    
    ## P01 - Late Delivery Compensation
    When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or

**F02**

     more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.
    
    ## P02 - Refund Timelines
    Approved refunds go back to the original paym

**F03**

    ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl

## Ranking

Both indexes use 384-dimensional MiniLM vectors. Maximum absolute cosine
difference from scikit-learn across all 66 section pairs was 3.33e-16.
Fixed hits require any character overlap with the gold section. Keyword search
counts distinct shared non-stop words. Ties preserve handbook order.

| index | hit@1 | hit@3 |
| --- | --- | --- |
| section | 10/12 (83.33%) | 11/12 (91.67%) |
| fixed | 10/12 (83.33%) | 11/12 (91.67%) |
| keyword | 5/12 (41.67%) | 8/12 (66.67%) |

| query | gold | section | fixed | keyword | score | citation |
| --- | --- | --- | --- | --- | --- | --- |
| My food reached after an hour, do I get anything for the wait? | P01 | P04 | F05 | P04 | 0.446 | [P04] |
| How long until the money is back in my bank account after cancelling? | P02 | P02 | F03 | P05 | 0.53396 | [P02] |
| They forgot to include my raita | P03 | P03 | F04 | P01 | 0.30799 | [P03] |
| The biryani was stone cold and soggy when it arrived | P04 | P04 | F05 | P04 | 0.27628 | [P04] |
| Amount debited from my UPI but the order did not go through | P05 | P05 | F06 | P02 | 0.51902 | [P05] |
| Can I pay by cash for a 3000 rupee order? | P06 | P06 | F08 | P01 | 0.55066 | [P06] |
| I changed my mind right after placing the order, any charge? | P07 | P07 | F09 | P07 | 0.40879 | [P07] |
| Can I use two coupons together? | P08 | P08 | F10 | P01 | 0.42465 | [P08] |
| I got a new SIM and need to update my registered number | P09 | P09 | F11 | P09 | 0.49054 | [P09] |
| The app freezes whenever I open the cart | P10 | P10 | F13 | P10 | 0.53062 | [P10] |
| Do Gold members pay delivery fee on small orders? | P11 | P11 | F08 | P11 | 0.66229 | [P11] |
| Nobody solved my issue for three days, who do I talk to? | P12 | P03 | F15 | P02 | 0.33224 | [P03] |
| What is the capital of Australia? | OUT | P11 | F05 | P01 | 0.02069 | refused |
| Recommend a good laptop under 60000 rupees | OUT | P10 | F11 | P01 | 0.13807 | refused |
| How do I invest in mutual funds? | OUT | P02 | F13 | P01 | 0.04619 | refused |

Scores and citations use section search. The first twelve rows determine hit rates.
For question 1, food and hour resemble the food complaint deadline in both semantic
indexes. For question 12, the indirect request to talk to someone lacks an explicit
escalation cue. Fixed search also loses the Gold benefit in question 11 because
delivery and orders match the cash policy fragment.

Keyword misses recovered by section embeddings include bank money back versus
refunds (2), forgotten raita versus missing item (3), debited versus deducted (5),
rupees versus INR and an order-word tie (6), and coupons versus promo codes (8).
Fixed search additionally links unresolved tickets to an unsolved issue (12).

## Refusal check

The highest unrelated score was 0.13807 and the lowest
in-scope score was 0.27628. MIN_SCORE = 0.2
falls between them. Correct citations numbered 10/12, with 0
false refusals and 3/3 exact unrelated refusals.
This small calibration set doubles as the evaluation set. Similarity alone cannot
guarantee a correct answer.

## Updating the handbook

Retrieval keeps the operative rule in one editable source.  
If 30 or 60 minutes changes, update the handbook and rebuild the index.  
Update the compensation tool and boundary tests at the same time.  
A citation lets staff check the exact wording behind a decision.  
Fine-tuning can leave old limits in the weights and needs fresh examples.  
Refund risk instead depends on patterns across many historical orders.  
A trained classifier estimates those probabilities from labeled outcomes.
