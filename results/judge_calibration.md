# Judge calibration

Agreement of each judge with the hand-labelled key (`data/eval/judge_key.jsonl`, non-refused answers only). False-pass = share of truly wrong answers the judge passed; false-fail = share of truly right answers it failed.

| judge | n | agreement | kappa | false-pass | false-fail | judge says correct | errors | s/call |
|---|---|---|---|---|---|---|---|---|
| ollama:granite4.1:8b | 54 | 0.815 | 0.372 | 0.714 | 0.000 | 0.926 | 2 | 7.4 |
| ollama:qwen3.5:9b | 52 | 0.865 | 0.702 | 0.067 | 0.162 | 0.615 | 4 | 9.7 |
| ollama:phi4:14b | 56 | 0.946 | 0.871 | 0.062 | 0.050 | 0.696 | 0 | 36.0 |
