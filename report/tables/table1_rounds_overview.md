**Overview of the experimental rounds**

| Round | Algorithm | Objectives / change | Steps | Seeds | Observation | Result (waiting ratio, <1 better) |
|---|---|---|---|---|---|---|
| 1 pilot | PCN, Envelope | co2 + queue (old KPIs) | 30k | 1 | actuated exploration; PCN picks SUMO-actuated action 94% of time | worse than fixed-time (2x waiting) |
| 2 long | PCN, Envelope | co2 + queue (old KPIs) | 300k | 3 | no actuated exploration; Envelope never switches | all worse than fixed-time |
| 2b sweep | Envelope | co2 + queue | 100k | 6 configs | hyper-parameters do not fix the stuck policy | root cause: insertion backlog invisible |
| 3 | Envelope | co2 + queue, incl. insertion backlog (vehicles waiting to enter) | 300k | 3 | first configuration that beats fixed-time | best/fixed = 0.84 (median 0.87) |
| 3 | PCN | co2 + queue, incl. insertion backlog (vehicles waiting to enter) | 300k | 3 | does not generalise from 8 training scenarios | best/fixed = 2.05 (median 2.27) |
| 4 | Envelope | main wait + side max wait (+co2) | 300k | 3+3 | collapses to the two extremes | no preference beats fixed-time front |
| 5A | Envelope | co2 + queue, +since-green input | 300k | 2 | no gain | best/fixed = 1.08 (median 1.39) |
| 5B | Envelope | same, 64 units | 1M | 2 | collapse after ~400k steps | best/fixed = 3.99 (median 4.01) |
| 5C | Envelope | same, 256 units | 1M | 2 | seed 43 at parity with fixed-time | best/fixed = 1.02 (median 1.27) |
| 6 | Envelope | SMDP discount + normalisation + history | 300k | 5 | 2/5 seeds collapse | best/fixed = 1.10 (median 1.31) |
