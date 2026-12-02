# Stage 21A results

All accuracies are out-of-fold over the three recording sessions; chance is 10% for ten goals and 1/6 for six goal groups.
The camera, reader, windows, and analysis were fixed in `PREREG.md` before feature extraction.

| Reader | View | Window | Mode | Accuracy | 95% clip-bootstrap CI | 6-group accuracy |
|---|---|---|---|---:|---:|---:|
| siglip | tren | S | S | 0.125 | [0.070, 0.183] | 0.250 |
| siglip | tren | Pre | S | 0.125 | [0.070, 0.183] | 0.250 |
| siglip | tren | On+0.5 | S | 0.125 | [0.070, 0.183] | 0.250 |
| siglip | tren | On+1 | S | 0.125 | [0.070, 0.183] | 0.250 |
| siglip | tren | On+2 | S | 0.125 | [0.070, 0.183] | 0.250 |
| siglip | tren | p25 | S | 0.125 | [0.070, 0.183] | 0.250 |
| siglip | tren | p50 | S | 0.125 | [0.070, 0.183] | 0.250 |
| siglip | tren | p75 | S | 0.125 | [0.070, 0.183] | 0.250 |
| siglip | tren | p100 | S | 0.125 | [0.070, 0.183] | 0.250 |
| siglip | ego | S | S | 0.133 | [0.076, 0.194] | 0.183 |
| siglip | ego | Pre | S | 0.133 | [0.076, 0.194] | 0.183 |
| siglip | ego | On+0.5 | S | 0.133 | [0.076, 0.194] | 0.183 |
| siglip | ego | On+1 | S | 0.133 | [0.076, 0.194] | 0.183 |
| siglip | ego | On+2 | S | 0.133 | [0.076, 0.194] | 0.183 |
| siglip | ego | p25 | S | 0.133 | [0.076, 0.194] | 0.183 |
| siglip | ego | p50 | S | 0.133 | [0.076, 0.194] | 0.183 |
| siglip | ego | p75 | S | 0.133 | [0.076, 0.194] | 0.183 |
| siglip | ego | p100 | S | 0.133 | [0.076, 0.194] | 0.183 |
| siglip | tren+ego | S | S | 0.150 | [0.090, 0.215] | 0.250 |
| siglip | tren+ego | Pre | S | 0.150 | [0.090, 0.215] | 0.250 |
| siglip | tren+ego | On+0.5 | S | 0.150 | [0.090, 0.215] | 0.250 |
| siglip | tren+ego | On+1 | S | 0.150 | [0.090, 0.215] | 0.250 |
| siglip | tren+ego | On+2 | S | 0.150 | [0.090, 0.215] | 0.250 |
| siglip | tren+ego | p25 | S | 0.150 | [0.090, 0.215] | 0.250 |
| siglip | tren+ego | p50 | S | 0.150 | [0.090, 0.215] | 0.250 |
| siglip | tren+ego | p75 | S | 0.150 | [0.090, 0.215] | 0.250 |
| siglip | tren+ego | p100 | S | 0.150 | [0.090, 0.215] | 0.250 |
| videomae | tren | S | S | 0.142 | [0.087, 0.201] | 0.233 |
| videomae | tren | Pre | S | 0.142 | [0.087, 0.201] | 0.233 |
| videomae | tren | On+0.5 | S | 0.142 | [0.087, 0.201] | 0.233 |
| videomae | tren | On+1 | S | 0.142 | [0.087, 0.201] | 0.233 |
| videomae | tren | On+2 | S | 0.142 | [0.087, 0.201] | 0.233 |
| videomae | tren | p25 | S | 0.142 | [0.087, 0.201] | 0.233 |
| videomae | tren | p50 | S | 0.142 | [0.087, 0.201] | 0.233 |
| videomae | tren | p75 | S | 0.142 | [0.087, 0.201] | 0.233 |
| videomae | tren | p100 | S | 0.142 | [0.087, 0.201] | 0.233 |
| videomae | ego | S | S | 0.083 | [0.037, 0.136] | 0.158 |
| videomae | ego | Pre | S | 0.083 | [0.037, 0.136] | 0.158 |
| videomae | ego | On+0.5 | S | 0.083 | [0.037, 0.136] | 0.158 |
| videomae | ego | On+1 | S | 0.083 | [0.037, 0.136] | 0.158 |
| videomae | ego | On+2 | S | 0.083 | [0.037, 0.136] | 0.158 |
| videomae | ego | p25 | S | 0.083 | [0.037, 0.136] | 0.158 |
| videomae | ego | p50 | S | 0.083 | [0.037, 0.136] | 0.158 |
| videomae | ego | p75 | S | 0.083 | [0.037, 0.136] | 0.158 |
| videomae | ego | p100 | S | 0.083 | [0.037, 0.136] | 0.158 |
| videomae | tren+ego | S | S | 0.117 | [0.064, 0.174] | 0.175 |
| videomae | tren+ego | Pre | S | 0.117 | [0.064, 0.174] | 0.175 |
| videomae | tren+ego | On+0.5 | S | 0.117 | [0.064, 0.174] | 0.175 |
| videomae | tren+ego | On+1 | S | 0.117 | [0.064, 0.174] | 0.175 |
| videomae | tren+ego | On+2 | S | 0.117 | [0.064, 0.174] | 0.175 |
| videomae | tren+ego | p25 | S | 0.117 | [0.064, 0.174] | 0.175 |
| videomae | tren+ego | p50 | S | 0.117 | [0.064, 0.174] | 0.175 |
| videomae | tren+ego | p75 | S | 0.117 | [0.064, 0.174] | 0.175 |
| videomae | tren+ego | p100 | S | 0.117 | [0.064, 0.174] | 0.175 |
| cat | tren | S | S | 0.100 | [0.053, 0.152] | 0.250 |
| cat | tren | Pre | S | 0.100 | [0.053, 0.152] | 0.250 |
| cat | tren | On+0.5 | S | 0.100 | [0.053, 0.152] | 0.250 |
| cat | tren | On+1 | S | 0.100 | [0.053, 0.152] | 0.250 |
| cat | tren | On+2 | S | 0.100 | [0.053, 0.152] | 0.250 |
| cat | tren | p25 | S | 0.100 | [0.053, 0.152] | 0.250 |
| cat | tren | p50 | S | 0.100 | [0.053, 0.152] | 0.250 |
| cat | tren | p75 | S | 0.100 | [0.053, 0.152] | 0.250 |
| cat | tren | p100 | S | 0.100 | [0.053, 0.152] | 0.250 |
| cat | ego | S | S | 0.142 | [0.082, 0.205] | 0.200 |
| cat | ego | Pre | S | 0.142 | [0.082, 0.205] | 0.200 |
| cat | ego | On+0.5 | S | 0.142 | [0.082, 0.205] | 0.200 |
| cat | ego | On+1 | S | 0.142 | [0.082, 0.205] | 0.200 |
| cat | ego | On+2 | S | 0.142 | [0.082, 0.205] | 0.200 |
| cat | ego | p25 | S | 0.142 | [0.082, 0.205] | 0.200 |
| cat | ego | p50 | S | 0.142 | [0.082, 0.205] | 0.200 |
| cat | ego | p75 | S | 0.142 | [0.082, 0.205] | 0.200 |
| cat | ego | p100 | S | 0.142 | [0.082, 0.205] | 0.200 |
| cat | tren+ego | S | S | 0.125 | [0.069, 0.184] | 0.208 |
| cat | tren+ego | Pre | S | 0.125 | [0.069, 0.184] | 0.208 |
| cat | tren+ego | On+0.5 | S | 0.125 | [0.069, 0.184] | 0.208 |
| cat | tren+ego | On+1 | S | 0.125 | [0.069, 0.184] | 0.208 |
| cat | tren+ego | On+2 | S | 0.125 | [0.069, 0.184] | 0.208 |
| cat | tren+ego | p25 | S | 0.125 | [0.069, 0.184] | 0.208 |
| cat | tren+ego | p50 | S | 0.125 | [0.069, 0.184] | 0.208 |
| cat | tren+ego | p75 | S | 0.125 | [0.069, 0.184] | 0.208 |
| cat | tren+ego | p100 | S | 0.125 | [0.069, 0.184] | 0.208 |
| siglip | tren | S | S+M | 0.125 | [0.070, 0.183] | 0.250 |
| siglip | tren | Pre | S+M | 0.158 | [0.097, 0.225] | 0.292 |
| siglip | tren | On+0.5 | S+M | 0.150 | [0.090, 0.214] | 0.267 |
| siglip | tren | On+1 | S+M | 0.192 | [0.125, 0.263] | 0.308 |
| siglip | tren | On+2 | S+M | 0.192 | [0.126, 0.263] | 0.325 |
| siglip | tren | p25 | S+M | 0.175 | [0.112, 0.243] | 0.300 |
| siglip | tren | p50 | S+M | 0.217 | [0.147, 0.291] | 0.350 |
| siglip | tren | p75 | S+M | 0.167 | [0.105, 0.234] | 0.325 |
| siglip | tren | p100 | S+M | 0.258 | [0.183, 0.340] | 0.400 |
| siglip | ego | S | S+M | 0.133 | [0.076, 0.194] | 0.183 |
| siglip | ego | Pre | S+M | 0.192 | [0.124, 0.264] | 0.325 |
| siglip | ego | On+0.5 | S+M | 0.250 | [0.174, 0.329] | 0.375 |
| siglip | ego | On+1 | S+M | 0.283 | [0.206, 0.361] | 0.458 |
| siglip | ego | On+2 | S+M | 0.342 | [0.264, 0.423] | 0.542 |
| siglip | ego | p25 | S+M | 0.283 | [0.207, 0.360] | 0.442 |
| siglip | ego | p50 | S+M | 0.333 | [0.258, 0.409] | 0.517 |
| siglip | ego | p75 | S+M | 0.367 | [0.284, 0.449] | 0.525 |
| siglip | ego | p100 | S+M | 0.425 | [0.338, 0.510] | 0.533 |
| siglip | tren+ego | S | S+M | 0.150 | [0.090, 0.215] | 0.250 |
| siglip | tren+ego | Pre | S+M | 0.192 | [0.124, 0.262] | 0.292 |
| siglip | tren+ego | On+0.5 | S+M | 0.250 | [0.175, 0.326] | 0.342 |
| siglip | tren+ego | On+1 | S+M | 0.292 | [0.212, 0.372] | 0.433 |
| siglip | tren+ego | On+2 | S+M | 0.342 | [0.262, 0.424] | 0.483 |
| siglip | tren+ego | p25 | S+M | 0.233 | [0.163, 0.304] | 0.350 |
| siglip | tren+ego | p50 | S+M | 0.325 | [0.247, 0.405] | 0.475 |
| siglip | tren+ego | p75 | S+M | 0.358 | [0.274, 0.445] | 0.500 |
| siglip | tren+ego | p100 | S+M | 0.375 | [0.294, 0.457] | 0.508 |
| videomae | tren | S | S+M | 0.142 | [0.087, 0.201] | 0.233 |
| videomae | tren | Pre | S+M | 0.208 | [0.145, 0.273] | 0.342 |
| videomae | tren | On+0.5 | S+M | 0.217 | [0.149, 0.287] | 0.358 |
| videomae | tren | On+1 | S+M | 0.292 | [0.216, 0.370] | 0.450 |
| videomae | tren | On+2 | S+M | 0.317 | [0.243, 0.391] | 0.442 |
| videomae | tren | p25 | S+M | 0.292 | [0.213, 0.371] | 0.483 |
| videomae | tren | p50 | S+M | 0.417 | [0.341, 0.492] | 0.575 |
| videomae | tren | p75 | S+M | 0.525 | [0.437, 0.612] | 0.608 |
| videomae | tren | p100 | S+M | 0.708 | [0.631, 0.784] | 0.767 |
| videomae | ego | S | S+M | 0.083 | [0.037, 0.136] | 0.158 |
| videomae | ego | Pre | S+M | 0.358 | [0.276, 0.444] | 0.633 |
| videomae | ego | On+0.5 | S+M | 0.475 | [0.394, 0.558] | 0.750 |
| videomae | ego | On+1 | S+M | 0.475 | [0.400, 0.550] | 0.767 |
| videomae | ego | On+2 | S+M | 0.658 | [0.583, 0.731] | 0.867 |
| videomae | ego | p25 | S+M | 0.508 | [0.435, 0.583] | 0.750 |
| videomae | ego | p50 | S+M | 0.658 | [0.582, 0.733] | 0.850 |
| videomae | ego | p75 | S+M | 0.792 | [0.720, 0.858] | 0.908 |
| videomae | ego | p100 | S+M | 0.892 | [0.834, 0.944] | 0.950 |
| videomae | tren+ego | S | S+M | 0.117 | [0.064, 0.174] | 0.175 |
| videomae | tren+ego | Pre | S+M | 0.317 | [0.239, 0.395] | 0.500 |
| videomae | tren+ego | On+0.5 | S+M | 0.367 | [0.286, 0.448] | 0.608 |
| videomae | tren+ego | On+1 | S+M | 0.450 | [0.375, 0.522] | 0.692 |
| videomae | tren+ego | On+2 | S+M | 0.600 | [0.523, 0.677] | 0.800 |
| videomae | tren+ego | p25 | S+M | 0.467 | [0.390, 0.542] | 0.708 |
| videomae | tren+ego | p50 | S+M | 0.575 | [0.501, 0.649] | 0.733 |
| videomae | tren+ego | p75 | S+M | 0.783 | [0.714, 0.849] | 0.875 |
| videomae | tren+ego | p100 | S+M | 0.900 | [0.842, 0.950] | 0.925 |
| cat | tren | S | S+M | 0.100 | [0.053, 0.152] | 0.250 |
| cat | tren | Pre | S+M | 0.142 | [0.083, 0.204] | 0.275 |
| cat | tren | On+0.5 | S+M | 0.167 | [0.105, 0.233] | 0.275 |
| cat | tren | On+1 | S+M | 0.208 | [0.140, 0.280] | 0.367 |
| cat | tren | On+2 | S+M | 0.225 | [0.156, 0.299] | 0.408 |
| cat | tren | p25 | S+M | 0.208 | [0.138, 0.279] | 0.358 |
| cat | tren | p50 | S+M | 0.300 | [0.228, 0.373] | 0.408 |
| cat | tren | p75 | S+M | 0.408 | [0.321, 0.498] | 0.525 |
| cat | tren | p100 | S+M | 0.517 | [0.430, 0.607] | 0.625 |
| cat | ego | S | S+M | 0.142 | [0.082, 0.205] | 0.200 |
| cat | ego | Pre | S+M | 0.283 | [0.205, 0.364] | 0.467 |
| cat | ego | On+0.5 | S+M | 0.383 | [0.305, 0.463] | 0.600 |
| cat | ego | On+1 | S+M | 0.400 | [0.322, 0.478] | 0.625 |
| cat | ego | On+2 | S+M | 0.583 | [0.507, 0.660] | 0.750 |
| cat | ego | p25 | S+M | 0.467 | [0.391, 0.544] | 0.708 |
| cat | ego | p50 | S+M | 0.583 | [0.509, 0.657] | 0.742 |
| cat | ego | p75 | S+M | 0.683 | [0.612, 0.751] | 0.833 |
| cat | ego | p100 | S+M | 0.775 | [0.713, 0.834] | 0.883 |
| cat | tren+ego | S | S+M | 0.125 | [0.069, 0.184] | 0.208 |
| cat | tren+ego | Pre | S+M | 0.233 | [0.159, 0.309] | 0.367 |
| cat | tren+ego | On+0.5 | S+M | 0.283 | [0.209, 0.361] | 0.475 |
| cat | tren+ego | On+1 | S+M | 0.375 | [0.297, 0.456] | 0.550 |
| cat | tren+ego | On+2 | S+M | 0.492 | [0.411, 0.574] | 0.675 |
| cat | tren+ego | p25 | S+M | 0.367 | [0.286, 0.446] | 0.542 |
| cat | tren+ego | p50 | S+M | 0.467 | [0.384, 0.547] | 0.600 |
| cat | tren+ego | p75 | S+M | 0.675 | [0.593, 0.753] | 0.775 |
| cat | tren+ego | p100 | S+M | 0.783 | [0.710, 0.853] | 0.883 |

## Preregistered gates

- **R0:** PASS; cat/tren/S = 0.100 (limit 0.200).
- **H1:** PASS; p50 (S+M) − S = +0.200, 95% paired CI [+0.129, +0.274].
- **H2:** FAIL; On+1 − Pre = +0.067, 97.5% paired CI [+0.020, +0.121].

## On+0.5 resolvability subgroup

| Reader | View | Mode | Subset | n | Accuracy |
|---|---|---|---|---:|---:|
| siglip | tren | S | disambiguated_at_t_on | 60 | 0.150 |
| siglip | tren | S | requires_post_t_on | 60 | 0.100 |
| siglip | tren | S+M | disambiguated_at_t_on | 60 | 0.117 |
| siglip | tren | S+M | requires_post_t_on | 60 | 0.183 |
| siglip | ego | S | disambiguated_at_t_on | 60 | 0.217 |
| siglip | ego | S | requires_post_t_on | 60 | 0.050 |
| siglip | ego | S+M | disambiguated_at_t_on | 60 | 0.333 |
| siglip | ego | S+M | requires_post_t_on | 60 | 0.167 |
| siglip | tren+ego | S | disambiguated_at_t_on | 60 | 0.200 |
| siglip | tren+ego | S | requires_post_t_on | 60 | 0.100 |
| siglip | tren+ego | S+M | disambiguated_at_t_on | 60 | 0.333 |
| siglip | tren+ego | S+M | requires_post_t_on | 60 | 0.167 |
| videomae | tren | S | disambiguated_at_t_on | 60 | 0.233 |
| videomae | tren | S | requires_post_t_on | 60 | 0.050 |
| videomae | tren | S+M | disambiguated_at_t_on | 60 | 0.300 |
| videomae | tren | S+M | requires_post_t_on | 60 | 0.133 |
| videomae | ego | S | disambiguated_at_t_on | 60 | 0.100 |
| videomae | ego | S | requires_post_t_on | 60 | 0.067 |
| videomae | ego | S+M | disambiguated_at_t_on | 60 | 0.600 |
| videomae | ego | S+M | requires_post_t_on | 60 | 0.350 |
| videomae | tren+ego | S | disambiguated_at_t_on | 60 | 0.200 |
| videomae | tren+ego | S | requires_post_t_on | 60 | 0.033 |
| videomae | tren+ego | S+M | disambiguated_at_t_on | 60 | 0.533 |
| videomae | tren+ego | S+M | requires_post_t_on | 60 | 0.200 |
| cat | tren | S | disambiguated_at_t_on | 60 | 0.167 |
| cat | tren | S | requires_post_t_on | 60 | 0.033 |
| cat | tren | S+M | disambiguated_at_t_on | 60 | 0.217 |
| cat | tren | S+M | requires_post_t_on | 60 | 0.117 |
| cat | ego | S | disambiguated_at_t_on | 60 | 0.217 |
| cat | ego | S | requires_post_t_on | 60 | 0.067 |
| cat | ego | S+M | disambiguated_at_t_on | 60 | 0.533 |
| cat | ego | S+M | requires_post_t_on | 60 | 0.233 |
| cat | tren+ego | S | disambiguated_at_t_on | 60 | 0.200 |
| cat | tren+ego | S | requires_post_t_on | 60 | 0.050 |
| cat | tren+ego | S+M | disambiguated_at_t_on | 60 | 0.433 |
| cat | tren+ego | S+M | requires_post_t_on | 60 | 0.133 |

## Secondary repeat-stratified split

Descriptive four-fold split; each test fold contains one repetition per goal/session. It is not the primary inference.

| Window | Mode | Accuracy | 95% clip-bootstrap CI | 6-group accuracy |
|---|---|---:|---|---:|
| S | S | 0.117 | [0.063, 0.179] | 0.242 |
| S | S+M | 0.117 | [0.063, 0.179] | 0.242 |
| Pre | S | 0.117 | [0.063, 0.179] | 0.242 |
| Pre | S+M | 0.225 | [0.159, 0.297] | 0.467 |
| On+1 | S | 0.117 | [0.063, 0.179] | 0.242 |
| On+1 | S+M | 0.467 | [0.382, 0.548] | 0.717 |
| p25 | S | 0.117 | [0.063, 0.179] | 0.242 |
| p25 | S+M | 0.417 | [0.331, 0.505] | 0.642 |
| p50 | S | 0.117 | [0.063, 0.179] | 0.242 |
| p50 | S+M | 0.575 | [0.488, 0.659] | 0.717 |
| p75 | S | 0.117 | [0.063, 0.179] | 0.242 |
| p75 | S+M | 0.667 | [0.583, 0.751] | 0.783 |
| p100 | S | 0.117 | [0.063, 0.179] | 0.242 |
| p100 | S+M | 0.800 | [0.728, 0.869] | 0.850 |

All per-clip predictions, fold-level results, confidence intervals, negative controls, and confusion matrices are in the adjacent CSV files.
The data contain recordings from one person only; any positive conclusion is limited to cross-session performance for that person.
Part B robot rollouts were not run.
