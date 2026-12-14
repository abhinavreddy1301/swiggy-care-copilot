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
