# Evidence and interpretation

The CSV files preserve accepted author results; three are byte-identical copies. The hardware inventory replaces local absolute workspace paths with author_archive/ while preserving metric/device/checkpoint fields. Original and repository hashes are listed in `provenance/INPUTS.json`. They contain aggregated metrics and runtime records, not raw dataset rows or prediction arrays.

`T4_20261008_ALL3.csv`: original PKP2 and two narrow three-layer candidates, one public pass each in the same T4 session. PKP2 Mean F1 .9084194916924127, time 33.16337677800004 s, GFLOPs 444468.6284385284, reference score .9087877777639457. N13 has higher F1 but a lower reference score. n=1 does not establish timing variance.

`T4_20261007_ALL20.csv`: all ten paired rounds for PKP2/PKP3; keep all rounds. PKP2 mean reference score .9074469936, PKP3 .8966633048. Do not substitute the newer single time for a ten-round mean.

`THRESHOLD_POLICY_COMPARISON.csv`: saved-output comparisons of existing operating points, not a new public threshold fit.

`T4_PLOT_HARDWARE_AUDIT.csv`: the 15 plotted public deployment configurations are T4 measurements across different sessions. Training/internal CAL/AUDIT used RTX 4090; local weight edits used RTX 3050 Laptop GPU. The paper's weight-edit comparisons use internal rows and do not replace public T4 results.

`T4_20261218_6ROUND_ALL18.csv`, `T4_20261218_6ROUND_PAIRED.csv`, `T4_20261218_6ROUND_SUMMARY.json`: six counterbalanced permutations (18 whole-public passes) of PKP2, N13, and N2027 in a single bound Tesla T4 session (`torch 2.14.1+cu130`, `transformers 5.24.1`; bit-identical per-pass probabilities). PKP2 averages 36.92 ± 1.82 s (`S = .908036 ± .000364`, winning 4/6 rounds vs. N13 and 6/6 vs. N2027), vs. N13 44.09 ± 0.11 s (`S = .907896 ± .000023`) and N2027 44.15 ± 0.06 s (`S = .907388 ± .000012`). PKP2 shows a cold-GPU first-pass advantage (33.21 s in round 1 vs. 37.66 ± 0.01 s in warm rounds 2–6).

`LAYER_ABLATION_20261212.csv`: controlled two-seed (`13`, `2027`) teacher-layer ablation on the 21,462-row internal validation split comparing copied layers `[0,11]` (PKP2, cross-fit Mean F1 `.900965`, Weakness AP `.962552`), `[0,1]` (`.899732`, `.961323`), and `[10,11]` (`.838359`, `.886826`) under identical 53.77M architecture, teacher logits, head templates, and 8,048-update schedules.

Reference score: S=.6 MeanF1+.2 max(1-t/1000,0)+.2 max(1-GFLOPs/3000000,0). Historical executable accounting uses two forwards per batch and divides by two. Forward-only timing excludes model load, preprocessing, H2D, sigmoid and reporting. Profiler output is not complete operator accounting. Hidden evaluation and final organizer acceptance remain separate.
