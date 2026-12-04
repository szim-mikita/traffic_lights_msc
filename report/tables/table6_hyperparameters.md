**Training configuration of the key models**

| Model | Objectives | Steps | Hidden | LR | Gamma | Batch | Epsilon | Reward scales | Min green (s) | Episode (s) | Demand (veh/h/lane) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Envelope R3 seed 43 | co2+queue_length | 300,000 | 64 | 0.001 | 0.99 | 64 | 1.0->0.05 / 100000 | [10000.0, 10.0] | 5 | 900 | [100, 600] |
| PCN R3 seed 43 | co2+queue_length | 300,000 | 64 | 0.001 | 1.0 | 256 | 0.2->0.02 / 300000 | [10000.0, 10.0] | 5 | 900 | [100, 600] |
| Envelope R5 1M/256 seed 43 | co2+queue_length | 1,000,000 | 256 | 0.001 | 0.99 | 128 | 1.0->0.05 / 333333 | [10000.0, 10.0] | 5 | 900 | [100, 600] |
| Envelope R6 SMDP+norm+hist seed 46 | co2+queue_length | 300,000 | 64 | 0.001 | 0.99 | 64 | 1.0->0.1 / 150000 | [285000.0, 100.0] | 5 | 900 | [100, 600] |
