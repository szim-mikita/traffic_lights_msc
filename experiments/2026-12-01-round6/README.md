# Round 6 (branch exp/smdp-normalized-history)

Envelope, objectives co2 + queue_length, 300k steps, 5 training seeds (42-46), with
semi-Markov discount (--smdp-discount), reward normalisation (--reward-scales 285000 100),
4-step observation history and epsilon 1.0 -> 0.1 over 150k steps. Pareto evaluation on
10 held-out traffic seeds (100-109) against the catalogue-phase fixed-time plan
(18,408 veh*s waiting, 51.4 kg CO2, 2,623 veh/h).

Best point per seed (total waiting incl. backlog, veh*s): 42: 23,372; 43: 49,205 (collapsed
at most weights); 44: 24,169; 45: 73,653 (collapsed); 46: 20,326. None beats fixed-time.
