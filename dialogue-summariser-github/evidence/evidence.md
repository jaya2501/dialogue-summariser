# Milestone 3 testing evidence

## Machine

**cpu** Intel64 Family 6 Model 140 Stepping 2, GenuineIntel | **os** Windows 11 | **python** 3.13.9 | **torch** 2.15.0+cpu | **threads** 4 | **transformers** 5.22.1

## 1. Parity check (notebook vs application)

Notebook reference: cpu float32, torch 2.14.1+cu130, transformers 5.24.1.

| Input | Measure | Notebook | Application | Match (3 dp) |
|---|---|---|---|---|
| val_eval[0] | summary text |  |  | yes |
| val_eval[0] | confidence | 0.5697 | 0.5697 | yes |
| val_eval[0] | min_token_prob | 0.0000 | 0.0000 | yes |
| val_eval[0] | seq_logprob | -15.1924 | -15.1924 | yes |
| | summary | #Person2# has trouble breathing lately. #Person1# will send #Person3# to a pulmonary specialist for tests. | #Person2# has trouble breathing lately. #Person1# will send #Person3# to a pulmonary specialist for tests. | |
| val_eval[1] | summary text |  |  | yes |
| val_eval[1] | confidence | 0.6994 | 0.6994 | yes |
| val_eval[1] | min_token_prob | 0.1998 | 0.1998 | yes |
| val_eval[1] | seq_logprob | -8.2232 | -8.2232 | yes |
| | summary | #Person1# invites Jimmy to go to the gym. Jimmy refuses because he's on a weekly schedule. | #Person1# invites Jimmy to go to the gym. Jimmy refuses because he's on a weekly schedule. | |
| val_eval[2] | summary text |  |  | yes |
| val_eval[2] | confidence | 0.7201 | 0.7201 | yes |
| val_eval[2] | min_token_prob | 0.0578 | 0.0578 | yes |
| val_eval[2] | seq_logprob | -8.5381 | -8.5382 | yes |
| | summary | #Person1# wants to stop eating unhealthy foods. #Person2# says fruits, vegetables, and chicken are healthy. | #Person1# wants to stop eating unhealthy foods. #Person2# says fruits, vegetables, and chicken are healthy. | |

**Parity: PASS**

## 2. Unseen inputs (not from DialogSum)

| File | Summary | Confidence | Band | Flags | Seconds |
|---|---|---|---|---|---|
| 1_dentist_reschedule.txt | Priya wants to move the check-up to Friday at four. Receptionist offers Friday. | 0.591 | low | none | 2.39 |
| 2_flatmates_dishes.txt | Sam complains to Jordan about the pile of pans in the sink. They decide to make a rota. | 0.676 | typical | none | 2.74 |
| 3_headphones_return.txt | #Person2# tells #Person1# the left side of the wireless headphones keeps cutting out. The refund will go back on the card. | 0.618 | low | none | 2.44 |
| 4_thesis_extension.txt | Dr Okafor tells Supervisor that his laptop died last week and he lost about two chapters of notes. He asks for ten days to rebuild the missing parts properly. | 0.668 | typical | none | 3.35 |

## 3. Invalid inputs (through the Flask route)

| Case | HTTP status | Message shown | Crash? |
|---|---|---|---|
| Empty text box | 400 | The input is empty. Paste a conversation or upload a .txt file. | no |
| Whitespace only | 400 | The input is empty. Paste a conversation or upload a .txt file. | no |
| Too short | 400 | The conversation is too short (7 words). The model was trained on dialogues of at least 10 words. | no |
| Prose, not a dialogue | 400 | This does not look like a conversation. Put each turn on its own line as 'Name: what they said' (at least two turns), or use #Person1#: / #Person2#: tags. | no |
| Wrong file type (.pdf) | 400 | 'report.pdf' is not a supported file type. Upload a plain-text .txt file or paste the conversation into the box. | no |
| Image file (.png) | 400 | 'photo.png' is not a supported file type. Upload a plain-text .txt file or paste the conversation into the box. | no |
| Non-UTF-8 .txt | 400 | 'latin_bytes.txt' is not UTF-8 text. Save it as plain text (UTF-8) and try again. | no |
| Upload over 100 KB | 413 | The upload is larger than 100 KB. This model is built for short conversations. | no |
| JSON API, empty | 400 | The input is empty. Paste a conversation or upload a .txt file. | no |

**All invalid inputs handled: YES**

## 4. Time for one prediction on this CPU

Input: `examples/unseen/1_dentist_reschedule.txt`, 1 warm-up + 10 runs, beam search (4 beams) + confidence re-scoring, 4 threads.

| Median | Fastest | Slowest | One request through Flask |
|---|---|---|---|
| 2.35 s | 2.29 s | 2.47 s | 2.37 s |
