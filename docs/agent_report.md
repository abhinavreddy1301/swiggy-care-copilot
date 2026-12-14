# Care agent

## Decisions in priority order

| Input | Action |
| --- | --- |
| Empty, malformed or multiple distinct references | Ask for a correction without a tool |
| Explicit ID or delay follow-up with a remembered ID | Look up the order regardless of category. Stop on a missing order. Otherwise calculate P01 credit and score risk for internal review |
| Earlier question | Quote the most similar past user message with its turn number |
| Identity or order reminder | Read the fact dictionary |
| Simple greeting | Greet directly |
| Remaining classified messages | Use the category to identify the care topic and search the handbook. Refuse below 0.20 |
| No usable text | Refuse |

The trace records the rule applied and observations. Credit uses measured delay
alone. A risk flag cannot change the amount. The history column counts words
before processing the new message. Recall excludes the current turn.

Turn 3 uses the order ID from key facts and reruns the tools. Turn 11 reads
the same dictionary after the initial messages have left the prompt window.
Turn 12 uses vector memory to recover turn 6. The similarity appears in the log.

## Agent design

One controller can enforce the order lookup before any other order operation.  
It keeps the session facts and the history budget in one place.  
The same trace can explain a refusal or an order credit.  
I would split the workflow if risk review required separate permissions.  
An intake agent would validate the request and pass a verified order ID to risk review.  
The risk agent would return only the review flag to intake.  
A policy agent would receive a redacted question and return a citation and quotation.  
Intake would combine those results and keep ownership of the conversation.


## Session

### Turn 1

User — Hi, I am Aarav from Pune.

Copilot — Hello! How can I help with your order?

Tools — none. History at input — 0 words. Dropped — False. Recall — none.

### Turn 2

User — My order ORD000266 was very late.

Copilot — ORD000266 arrived 104 minutes late. Delay credit is INR 100. [P01]

Tools — get_order_details, check_delay_compensation, predict_refund_risk. History at input — 14 words. Dropped — False. Recall — turn 1 (0.15235).

### Turn 3

User — Will I get any compensation for it?

Copilot — ORD000266 arrived 104 minutes late. Delay credit is INR 100. [P01]

Tools — get_order_details, check_delay_compensation, predict_refund_risk. History at input — 31 words. Dropped — False. Recall — turn 2 (0.11316), turn 1 (0.04514).

### Turn 4

User — Also what is the refund timeline for UPI?

Copilot — Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]

Tools — search_policy. History at input — 49 words. Dropped — False. Recall — turn 2 (0.27070), turn 3 (0.21779).

### Turn 5

User — Can I use two promo codes next time?

Copilot — Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]

Tools — search_policy. History at input — 102 words. Dropped — False. Recall — turn 2 (0.23986), turn 3 (0.15326).

### Turn 6

User — How do I change my registered mobile number?

Copilot — The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]

Tools — search_policy. History at input — 137 words. Dropped — False. Recall — turn 5 (0.22030), turn 2 (0.13473).

### Turn 7

User — Do Gold members get free delivery?

Copilot — Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]

Tools — search_policy. History at input — 148 words. Dropped — True. Recall — turn 2 (0.19212), turn 3 (0.18787).

### Turn 8

User — The app freezes on the cart page.

Copilot — For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]

Tools — search_policy. History at input — 115 words. Dropped — True. Recall — turn 2 (0.18817), turn 7 (0.12961).

### Turn 9

User — What is the cancellation fee after the restaurant accepts?

Copilot — An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]

Tools — search_policy. History at input — 148 words. Dropped — True. Recall — turn 4 (0.32413), turn 7 (0.30651).

### Turn 10

User — Is Cash on Delivery allowed for a 2500 rupee order?

Copilot — Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]

Tools — search_policy. History at input — 131 words. Dropped — True. Recall — turn 7 (0.41997), turn 9 (0.23025).

### Turn 11

User — Remind me which order I complained about and what is my name?

Copilot — Name Aarav, city Pune, order ORD000266. [MEMORY]

Tools — none. History at input — 134 words. Dropped — True. Recall — turn 2 (0.49216), turn 3 (0.18800).

### Turn 12

User — What did I ask earlier about changing my number?

Copilot — On turn 6 you asked How do I change my registered mobile number? [MEMORY]

Tools — none. History at input — 146 words. Dropped — True. Recall — turn 6 (0.55521), turn 11 (0.30590).

## Fresh sessions

| message | tools | answer | match |
| --- | --- | --- | --- |
| ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | ORD000266 arrived 104 minutes late. Delay credit is INR 100. [P01] | True |
| Order ORD000047 arrived late | get_order_details, check_delay_compensation, predict_refund_risk | ORD000047 arrived 58 minutes late. Delay credit is INR 50. [P01] | True |
| ORD000009 reached after a long wait | get_order_details, check_delay_compensation, predict_refund_risk | ORD000009 arrived 30 minutes late. Delay credit is INR 50. [P01] | True |
| ORD000001 was a bit late | get_order_details, check_delay_compensation, predict_refund_risk | ORD000001 arrived 29 minutes late. Delay credit is INR 0. [P01] | True |
| ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | ORD000002 arrived 8 minutes late. Delay credit is INR 0. [P01] | True |
| ORD999999 never reached me | get_order_details | Sorry, I couldn't find that order. Please check the ID. | True |
| Where is ORD00026? | none | Please provide one order ID in the format ORD followed by six digits. | True |
| How long does a card refund take? | search_policy | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | True |
| (whitespace) | none | Please enter a message so I can help. | True |
