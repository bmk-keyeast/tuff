## DeepSeek-V4.1-Flash-1017 forward pass, streamed from the checkpoint

1024 tokens of each text (english, korean, code), 40 layers, DeepSeek's reference model.py on CPU (fp32 activations, the checkpoint's FP8/FP4 weights). Wall time 81 min on a GitHub runner.

Perplexity (checks the harness): english 1.519, korean 4.162, code 2.277.

### Static placement by a domain profile

Hit rate = share of the 6 routed experts per token and layer that the devices hold, when they hold a given share of all 15,360 experts, picked by a profile (expert use counts) from the first 512 tokens of a text. Measured on the last 512 tokens of each text, so a profile never scores the tokens it was made from. 'own second half' places by the measured tokens' own counts (upper bound).

| Profile | Measured on | 15% (2,304) | 25% (3,840) | 33% (5,068) | 40% (6,144) | 46% (7,065) | 55% (8,448) | 70% (10,752) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| uniform | any | 15.0% | 25.0% | 33.0% | 40.0% | 46.0% | 55.0% | 70.0% |
| own second half | english | 80.8% | 91.2% | 95.5% | 97.6% | 98.8% | 100.0% | 100.0% |
| english | english | 75.6% | 86.0% | 90.6% | 93.2% | 94.9% | 96.7% | 97.9% |
| korean | english | 26.6% | 37.6% | 46.4% | 53.3% | 59.2% | 65.6% | 74.0% |
| code | english | 8.5% | 19.5% | 28.8% | 37.7% | 44.4% | 54.2% | 69.4% |
| all three mixed | english | 58.1% | 72.1% | 80.1% | 85.5% | 89.0% | 93.1% | 96.9% |
| own second half | korean | 89.5% | 95.7% | 98.2% | 99.3% | 100.0% | 100.0% | 100.0% |
| english | korean | 20.9% | 32.3% | 42.8% | 49.7% | 56.8% | 65.9% | 78.1% |
| korean | korean | 83.5% | 90.0% | 93.2% | 95.1% | 96.3% | 97.1% | 98.4% |
| code | korean | 14.3% | 23.4% | 32.8% | 40.7% | 46.5% | 54.0% | 69.6% |
| all three mixed | korean | 74.3% | 82.5% | 87.1% | 90.5% | 92.7% | 95.3% | 98.2% |
| own second half | code | 76.1% | 87.4% | 92.8% | 95.8% | 97.6% | 99.1% | 100.0% |
| english | code | 9.3% | 18.5% | 26.7% | 34.1% | 39.1% | 48.9% | 65.0% |
| korean | code | 18.1% | 28.0% | 35.6% | 41.8% | 48.1% | 55.5% | 69.4% |
| code | code | 66.2% | 78.4% | 84.3% | 88.6% | 91.2% | 94.0% | 97.1% |
| all three mixed | code | 48.8% | 63.5% | 72.7% | 79.3% | 84.3% | 90.0% | 95.7% |

Share of a token's experts that the previous token also used, same layer: english 37.6%, korean 49.0%, code 30.3%.
Share of routings that go to the 10% most used experts: english 69.9%, korean 82.3%, code 63.7%.

### Adaptive cache (simulated on the second halves)

Starts from a profile's placement. A miss runs on the CPU and is copied to a device for the next token, evicting the least recently used; 'copies' caps the copies per token (0 = static). One expert is ~13 MB at 3 bits/weight, ~19 MB in FP4, so 5 copies per token at 60 t/s move 4-6 GB/s over PCIe and out of host RAM. Cells: hit rate (copies per token actually made).


25% of experts on devices (3,840):

| Profile | Text | 0 copies | 2 copies | 5 copies | 10 copies | 25 copies |
|---|---|---:|---:|---:|---:|---:|
| english | english | 86.0% (0.0) | 85.7% (2.0) | 85.5% (5.0) | 86.1% (10.0) | 87.0% (22.1) |
| korean | korean | 90.0% (0.0) | 90.8% (2.0) | 91.7% (5.0) | 92.4% (9.6) | 92.7% (16.4) |
| code | code | 78.4% (0.0) | 79.0% (2.0) | 79.5% (5.0) | 79.9% (10.0) | 81.8% (23.7) |
| all three mixed | english | 72.1% (0.0) | 74.4% (2.0) | 77.5% (5.0) | 81.7% (10.0) | 85.7% (22.7) |
| all three mixed | korean | 82.5% (0.0) | 84.4% (2.0) | 87.2% (5.0) | 90.3% (9.9) | 92.0% (17.5) |
| all three mixed | code | 63.5% (0.0) | 66.0% (2.0) | 70.1% (5.0) | 74.6% (10.0) | 80.0% (23.8) |
| all three mixed | english then korean then code | 72.7% (0.0) | 64.2% (2.0) | 60.6% (5.0) | 71.2% (10.0) | 83.7% (21.6) |

33% of experts on devices (5,068):

| Profile | Text | 0 copies | 2 copies | 5 copies | 10 copies | 25 copies |
|---|---|---:|---:|---:|---:|---:|
| english | english | 90.6% (0.0) | 90.8% (2.0) | 91.3% (5.0) | 91.7% (9.5) | 92.3% (16.3) |
| korean | korean | 93.2% (0.0) | 94.2% (2.0) | 95.3% (4.8) | 95.6% (8.0) | 95.6% (10.4) |
| code | code | 84.3% (0.0) | 85.3% (2.0) | 86.3% (5.0) | 87.2% (10.0) | 88.0% (20.6) |
| all three mixed | english | 80.1% (0.0) | 81.8% (2.0) | 84.8% (5.0) | 88.5% (9.8) | 91.1% (17.8) |
| all three mixed | korean | 87.1% (0.0) | 88.7% (2.0) | 91.4% (5.0) | 93.9% (9.0) | 94.7% (12.5) |
| all three mixed | code | 72.7% (0.0) | 74.8% (2.0) | 78.5% (5.0) | 83.2% (10.0) | 86.7% (21.0) |
| all three mixed | english then korean then code | 80.0% (0.0) | 72.0% (2.0) | 69.9% (5.0) | 79.7% (9.7) | 88.9% (17.5) |

46% of experts on devices (7,065):

| Profile | Text | 0 copies | 2 copies | 5 copies | 10 copies | 25 copies |
|---|---|---:|---:|---:|---:|---:|
| english | english | 94.9% (0.0) | 95.8% (2.0) | 96.3% (4.5) | 96.5% (6.7) | 96.5% (8.2) |
| korean | korean | 96.3% (0.0) | 97.3% (1.9) | 97.9% (3.6) | 98.0% (4.5) | 98.1% (4.7) |
| code | code | 91.2% (0.0) | 92.4% (2.0) | 93.4% (4.9) | 94.2% (8.8) | 94.6% (12.6) |
| all three mixed | english | 89.0% (0.0) | 90.4% (2.0) | 92.7% (4.9) | 94.5% (8.1) | 95.3% (10.7) |
| all three mixed | korean | 92.7% (0.0) | 94.1% (2.0) | 95.9% (4.6) | 96.8% (6.5) | 97.0% (7.1) |
| all three mixed | code | 84.3% (0.0) | 86.0% (2.0) | 88.9% (5.0) | 92.0% (9.3) | 93.7% (14.3) |
| all three mixed | english then korean then code | 88.6% (0.0) | 81.5% (2.0) | 83.2% (4.9) | 89.4% (8.3) | 94.1% (11.4) |

55% of experts on devices (8,448):

| Profile | Text | 0 copies | 2 copies | 5 copies | 10 copies | 25 copies |
|---|---|---:|---:|---:|---:|---:|
| english | english | 96.7% (0.0) | 97.4% (1.9) | 97.9% (3.5) | 98.0% (4.3) | 98.1% (4.7) |
| korean | korean | 97.1% (0.0) | 98.3% (1.7) | 98.6% (2.7) | 98.7% (3.0) | 98.7% (3.1) |
| code | code | 94.0% (0.0) | 95.2% (2.0) | 96.3% (4.6) | 96.6% (6.8) | 96.8% (7.8) |
| all three mixed | english | 93.1% (0.0) | 94.2% (2.0) | 95.8% (4.6) | 96.7% (6.4) | 96.9% (7.3) |
| all three mixed | korean | 95.3% (0.0) | 96.7% (2.0) | 97.7% (3.8) | 97.9% (4.7) | 98.0% (4.9) |
| all three mixed | code | 90.0% (0.0) | 91.6% (2.0) | 93.9% (4.9) | 95.5% (7.9) | 96.0% (9.7) |
| all three mixed | english then korean then code | 92.8% (0.0) | 86.4% (2.0) | 88.9% (4.6) | 93.8% (6.8) | 96.0% (8.2) |

### MTP: DSpark draft acceptance (greedy)

DeepSeek's own draft head (the 3 mtp.* layers, inference/model.py forward_spec) drafting at every 8th position of each text's second half, on the main model's hidden states. Draft k counts where the text equals the main model's greedy picks up to that point and drafts 1..k-1 were accepted (so verification would see the same context); it is accepted when it equals the main model's greedy pick. 'Tokens per step' = 1 + expected accepted drafts when k drafts are verified together.

| Text | draft 1 | draft 2 | draft 3 | draft 4 | draft 5 | tokens/step, 1 drafts | tokens/step, 2 drafts | tokens/step, 3 drafts | tokens/step, 4 drafts | tokens/step, 5 drafts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| english | 52.5% (n=59) | 41.4% (n=29) | 45.5% (n=11) | 25.0% (n=4) | 0.0% (n=1) | 1.53 | 1.74 | 1.84 | 1.87 | 1.87 |
| korean | 56.1% (n=41) | 45.0% (n=20) | 85.7% (n=7) | 60.0% (n=5) | 100.0% (n=2) | 1.56 | 1.81 | 2.03 | 2.16 | 2.29 |
| code | 88.9% (n=54) | 83.0% (n=47) | 83.8% (n=37) | 86.7% (n=30) | 88.0% (n=25) | 1.89 | 2.63 | 3.24 | 3.78 | 4.25 |
| all | 66.2% (n=154) | 62.5% (n=96) | 76.4% (n=55) | 76.9% (n=39) | 85.7% (n=28) | 1.66 | 2.08 | 2.39 | 2.64 | 2.84 |

### Experts per layer when m consecutive tokens go through together (MTP verification)

| m tokens | unique experts per layer |
|---:|---:|
| 1 | 6.0 |
| 2 | 9.7 |
| 3 | 12.8 |
| 4 | 15.6 |
| 6 | 20.6 |
