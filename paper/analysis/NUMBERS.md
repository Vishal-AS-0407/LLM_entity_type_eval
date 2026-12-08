# Numbers for the paper

Built by `paper_numbers.py` (bootstrap 5000 paired resamples, seed 42) and `make_numbers_md.py`.
Checks against earlier score files: ALL PASS.
Units with no reply, scored as empty: none.

## A. SciERC: the five prompts and the allowed-label runs

100 documents, 1509 gold mentions (1509 after repeats are collapsed; 698 of the three retained types).

### Qwen3.8-27B
| Prompt | Mentions | Distinct labels | Share in schema (tier 1) | Share written as list string | Det exact P/R/F1 | Det fuzzy P/R/F1 | Det lenient P/R/F1 | Conf exact F1 | Conf fuzzy F1 | Type acc. given det. |
|---|---|---|---|---|---|---|---|---|---|---|
| no_schema | 1775 | 88 | 0.217 | 0.217 | 0.564 / 0.663 / 0.610 | 0.593 / 0.697 / 0.641 | 0.712 / 0.837 / 0.769 | 0.130 | 0.135 | 0.211 |
| names_only | 2003 | 6 | 1.000 | 1.000 | 0.523 / 0.695 / 0.597 | 0.557 / 0.739 / 0.635 | 0.674 / 0.895 / 0.769 | 0.426 | 0.446 | 0.702 |
| full_schema | 2009 | 6 | 1.000 | 1.000 | 0.547 / 0.728 / 0.624 | 0.580 / 0.772 / 0.662 | 0.692 / 0.921 / 0.790 | 0.464 | 0.489 | 0.738 |
| restricted | 867 | 3 | 1.000 | 1.000 | 0.631 / 0.362 / 0.460 | 0.687 / 0.395 / 0.502 | 0.860 / 0.494 / 0.628 | 0.355 | 0.375 | 0.747 |
| enum_no_schema | 1768 | 5 | 1.000 | 1.000 | 0.568 / 0.666 / 0.613 | 0.596 / 0.698 / 0.643 | 0.714 / 0.836 / 0.770 | 0.201 | 0.209 | 0.325 |
| enum_full_schema | 2036 | 6 | 1.000 | 1.000 | 0.551 / 0.744 / 0.633 | 0.583 / 0.787 / 0.670 | 0.687 / 0.927 / 0.789 | 0.473 | 0.495 | 0.740 |
| main | 1525 | 6 | 1.000 | 0.473 | 0.624 / 0.631 / 0.628 | 0.661 / 0.668 / 0.664 | 0.795 / 0.804 / 0.800 | 0.475 | 0.498 | 0.749 |
| main_rep1 | 1595 | 6 | 1.000 | 0.458 | 0.619 / 0.655 / 0.637 | 0.656 / 0.693 / 0.674 | 0.787 / 0.832 / 0.809 | 0.481 | 0.509 | 0.755 |
| main_rep2 | 1546 | 6 | 1.000 | 0.470 | 0.619 / 0.634 / 0.627 | 0.660 / 0.677 / 0.668 | 0.796 / 0.815 / 0.805 | 0.482 | 0.507 | 0.758 |

### gpt-oss-120b
| Prompt | Mentions | Distinct labels | Share in schema (tier 1) | Share written as list string | Det exact P/R/F1 | Det fuzzy P/R/F1 | Det lenient P/R/F1 | Conf exact F1 | Conf fuzzy F1 | Type acc. given det. |
|---|---|---|---|---|---|---|---|---|---|---|
| no_schema | 1341 | 128 | 0.200 | 0.200 | 0.597 / 0.530 / 0.561 | 0.653 / 0.581 / 0.615 | 0.780 / 0.693 / 0.734 | 0.102 | 0.113 | 0.184 |
| names_only | 1309 | 7 | 0.998 | 0.998 | 0.593 / 0.514 / 0.551 | 0.658 / 0.571 / 0.611 | 0.770 / 0.668 / 0.715 | 0.379 | 0.410 | 0.671 |
| full_schema | 1198 | 7 | 0.998 | 0.998 | 0.623 / 0.494 / 0.551 | 0.693 / 0.550 / 0.613 | 0.810 / 0.643 / 0.717 | 0.379 | 0.423 | 0.689 |
| restricted | 577 | 4 | 0.995 | 0.995 | 0.631 / 0.241 / 0.349 | 0.726 / 0.278 / 0.402 | 0.889 / 0.340 / 0.492 | 0.266 | 0.300 | 0.747 |
| enum_no_schema | 1310 | 12 | 0.986 | 0.986 | 0.601 / 0.522 / 0.558 | 0.662 / 0.575 / 0.615 | 0.778 / 0.675 / 0.723 | 0.253 | 0.279 | 0.453 |
| enum_full_schema | 1237 | 6 | 1.000 | 1.000 | 0.616 / 0.505 / 0.555 | 0.676 / 0.554 / 0.609 | 0.791 / 0.649 / 0.713 | 0.383 | 0.419 | 0.688 |
| main | 1328 | 6 | 1.000 | 0.517 | 0.618 / 0.544 / 0.579 | 0.684 / 0.602 / 0.640 | 0.811 / 0.714 / 0.759 | 0.433 | 0.473 | 0.739 |
| main_rep1 | 1265 | 6 | 1.000 | 0.535 | 0.632 / 0.530 / 0.577 | 0.692 / 0.581 / 0.632 | 0.822 / 0.689 / 0.750 | 0.428 | 0.464 | 0.735 |
| main_rep2 | 1325 | 6 | 1.000 | 0.528 | 0.614 / 0.539 / 0.574 | 0.675 / 0.593 / 0.632 | 0.808 / 0.710 / 0.756 | 0.429 | 0.467 | 0.740 |

## B. Schema contrasts on SciERC (difference in F1, 95% interval, P)

| Contrast | Score | Qwen3.8-27B | gpt-oss-120b |
|---|---|---|---|
| full_schema-no_schema | detection exact | +0.015 [-0.003, +0.032], P 0.100 | -0.010 [-0.035, +0.013], P 0.390 |
| full_schema-no_schema | detection fuzzy | +0.022 [+0.005, +0.039], P 0.016 | -0.002 [-0.025, +0.022], P 0.894 |
| full_schema-no_schema | detection lenient | +0.021 [+0.004, +0.037], P 0.010 | -0.017 [-0.038, +0.003], P 0.100 |
| full_schema-no_schema | conformance exact | +0.334 [+0.306, +0.360], P < 0.001 | +0.277 [+0.247, +0.305], P < 0.001 |
| full_schema-no_schema | conformance fuzzy | +0.354 [+0.326, +0.381], P < 0.001 | +0.310 [+0.279, +0.338], P < 0.001 |
| names_only-no_schema | detection exact | -0.013 [-0.032, +0.005], P 0.161 | -0.011 [-0.034, +0.012], P 0.355 |
| names_only-no_schema | detection fuzzy | -0.006 [-0.024, +0.011], P 0.517 | -0.004 [-0.025, +0.016], P 0.726 |
| names_only-no_schema | detection lenient | +0.000 [-0.014, +0.015], P 0.996 | -0.019 [-0.040, +0.003], P 0.096 |
| names_only-no_schema | conformance exact | +0.296 [+0.267, +0.324], P < 0.001 | +0.277 [+0.250, +0.304], P < 0.001 |
| names_only-no_schema | conformance fuzzy | +0.311 [+0.281, +0.339], P < 0.001 | +0.297 [+0.269, +0.327], P < 0.001 |
| full_schema-names_only | detection exact | +0.027 [+0.007, +0.049], P 0.007 | +0.000 [-0.021, +0.021], P 0.946 |
| full_schema-names_only | detection fuzzy | +0.027 [+0.007, +0.047], P 0.008 | +0.002 [-0.017, +0.021], P 0.826 |
| full_schema-names_only | detection lenient | +0.021 [+0.008, +0.034], P 0.004 | +0.001 [-0.017, +0.020], P 0.875 |
| full_schema-names_only | conformance exact | +0.038 [+0.015, +0.061], P < 0.001 | +0.000 [-0.027, +0.027], P 0.998 |
| full_schema-names_only | conformance fuzzy | +0.043 [+0.018, +0.067], P < 0.001 | +0.012 [-0.014, +0.038], P 0.346 |
| main-full_schema | detection exact | +0.003 [-0.017, +0.025], P 0.736 | +0.028 [+0.007, +0.048], P 0.009 |
| main-full_schema | detection fuzzy | +0.002 [-0.018, +0.023], P 0.822 | +0.027 [+0.006, +0.047], P 0.011 |
| main-full_schema | detection lenient | +0.009 [-0.009, +0.029], P 0.338 | +0.043 [+0.024, +0.061], P < 0.001 |
| main-full_schema | conformance exact | +0.011 [-0.009, +0.031], P 0.253 | +0.054 [+0.027, +0.080], P < 0.001 |
| main-full_schema | conformance fuzzy | +0.009 [-0.012, +0.030], P 0.391 | +0.050 [+0.024, +0.077], P < 0.001 |
| full_schema-no_schema | Δconformance − Δdetection (fuzzy) | +0.332 [+0.302, +0.362], P < 0.001 | +0.311 [+0.278, +0.344], P < 0.001 |

## C. Where the extra correctly typed mentions come from (full schema minus no schema, fuzzy, by gold type)

| Model | Extra total | Task, Method, Metric | Other three types | By type | Type acc. (Task, Method, Metric): none → full | Type acc. (other three): none → full |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | 638 | 175 | 463 | Generic +76, Material +73, Method +91, Metric +14, OtherScientificTerm +314, Task +70 | 0.424 → 0.704 | 0.000 → 0.764 |
| gpt-oss-120b | 411 | 110 | 301 | Generic +24, Material +61, Method +56, Metric +10, OtherScientificTerm +216, Task +44 | 0.351 → 0.593 | 0.000 → 0.788 |

## D. The three type prompt (scored on Task, Method and Metric gold only)

### Qwen3.8-27B
| Prompt | Mentions | Det exact P/R/F1 | Det fuzzy P/R/F1 | Det lenient P/R/F1 | Recall by type (fuzzy) |
|---|---|---|---|---|---|
| no_schema | 1775 | 0.282 / 0.716 / 0.404 | 0.296 / 0.754 / 0.425 | 0.366 / 0.930 / 0.525 | Method 0.798, Metric 0.731, Task 0.690 |
| full_schema | 2009 | 0.261 / 0.752 / 0.388 | 0.281 / 0.809 / 0.417 | 0.337 / 0.971 / 0.501 | Method 0.834, Metric 0.821, Task 0.767 |
| restricted | 867 | 0.517 / 0.642 / 0.573 | 0.556 / 0.691 / 0.616 | 0.655 / 0.814 / 0.726 | Method 0.715, Metric 0.687, Task 0.653 |
| full_schema_type_filtered | 685 | 0.580 / 0.569 / 0.574 | 0.625 / 0.613 / 0.619 | 0.730 / 0.716 / 0.723 | Method 0.640, Metric 0.657, Task 0.559 |

| Contrast | Det exact | Det fuzzy | Det lenient | ΔP / ΔR (fuzzy) |
|---|---|---|---|---|
| restricted-full_schema | +0.185 [+0.157, +0.212], P < 0.001 | +0.199 [+0.173, +0.224], P < 0.001 | +0.225 [+0.198, +0.251], P < 0.001 | +0.275 / -0.119 |
| restricted-no_schema | +0.168 [+0.142, +0.196], P < 0.001 | +0.191 [+0.166, +0.216], P < 0.001 | +0.201 [+0.174, +0.227], P < 0.001 | +0.260 / -0.063 |
| restricted-full_schema_type_filtered | -0.002 [-0.028, +0.024], P 0.937 | -0.003 [-0.028, +0.023], P 0.828 | +0.003 [-0.021, +0.026], P 0.782 | -0.069 / +0.077 |

Relative recall drop (fuzzy, all gold): against the full schema, retained types 0.147, deleted types 0.809 (ratio 5.5); against no schema, retained 0.086, deleted 0.781. By type against the full schema: Generic 0.739, Material 0.924, Method 0.143, Metric 0.164, OtherScientificTerm 0.790, Task 0.149.
Deleted-type gold mentions found (fuzzy, aligned against all gold, the basis of the drop above): full schema 601, three type 115.

### gpt-oss-120b
| Prompt | Mentions | Det exact P/R/F1 | Det fuzzy P/R/F1 | Det lenient P/R/F1 | Recall by type (fuzzy) |
|---|---|---|---|---|---|
| no_schema | 1341 | 0.306 / 0.589 / 0.403 | 0.342 / 0.658 / 0.450 | 0.409 / 0.785 / 0.538 | Method 0.738, Metric 0.478, Task 0.580 |
| full_schema | 1198 | 0.339 / 0.582 / 0.428 | 0.381 / 0.655 / 0.482 | 0.442 / 0.759 / 0.559 | Method 0.718, Metric 0.612, Task 0.567 |
| restricted | 577 | 0.523 / 0.433 / 0.474 | 0.608 / 0.503 / 0.551 | 0.697 / 0.576 / 0.631 | Method 0.549, Metric 0.478, Task 0.437 |
| full_schema_type_filtered | 420 | 0.619 / 0.372 / 0.465 | 0.705 / 0.424 / 0.530 | 0.805 / 0.484 / 0.605 | Method 0.456, Metric 0.463, Task 0.363 |

| Contrast | Det exact | Det fuzzy | Det lenient | ΔP / ΔR (fuzzy) |
|---|---|---|---|---|
| restricted-full_schema | +0.045 [+0.011, +0.079], P 0.007 | +0.069 [+0.033, +0.105], P < 0.001 | +0.072 [+0.040, +0.104], P < 0.001 | +0.227 / -0.152 |
| restricted-no_schema | +0.071 [+0.030, +0.110], P < 0.001 | +0.100 [+0.060, +0.140], P < 0.001 | +0.093 [+0.054, +0.133], P < 0.001 | +0.266 / -0.155 |
| restricted-full_schema_type_filtered | +0.009 [-0.024, +0.041], P 0.599 | +0.021 [-0.010, +0.052], P 0.180 | +0.026 [-0.004, +0.057], P 0.085 | -0.096 / +0.079 |

Relative recall drop (fuzzy, all gold): against the full schema, retained types 0.235, deleted types 0.813 (ratio 3.5); against no schema, retained 0.238, deleted 0.833. By type against the full schema: Generic 0.882, Material 0.940, Method 0.236, Metric 0.220, OtherScientificTerm 0.762, Task 0.237.
Deleted-type gold mentions found (fuzzy, aligned against all gold, the basis of the drop above): full schema 374, three type 70.

## E. Allowed labels (a strict list of the six types on the type field)

| Contrast | Score | Qwen3.8-27B | gpt-oss-120b |
|---|---|---|---|
| enum_full_schema-full_schema | detection fuzzy | +0.007 [-0.005, +0.019], P 0.225 | -0.004 [-0.028, +0.018], P 0.708 |
| enum_full_schema-full_schema | conformance fuzzy | +0.006 [-0.008, +0.020], P 0.359 | -0.004 [-0.029, +0.022], P 0.755 |
| enum_no_schema-no_schema | detection fuzzy | +0.003 [-0.009, +0.015], P 0.684 | +0.000 [-0.018, +0.018], P 0.982 |
| enum_no_schema-no_schema | conformance fuzzy | +0.074 [+0.047, +0.103], P < 0.001 | +0.166 [+0.139, +0.193], P < 0.001 |
| names_only-enum_no_schema | detection fuzzy | -0.008 [-0.027, +0.010], P 0.360 | -0.004 [-0.027, +0.019], P 0.730 |
| names_only-enum_no_schema | conformance fuzzy | +0.237 [+0.197, +0.275], P < 0.001 | +0.131 [+0.096, +0.167], P < 0.001 |
| enum_full_schema-enum_no_schema | detection fuzzy | +0.026 [+0.008, +0.044], P 0.005 | -0.006 [-0.032, +0.019], P 0.634 |
| enum_full_schema-enum_no_schema | conformance fuzzy | +0.286 [+0.250, +0.321], P < 0.001 | +0.140 [+0.099, +0.180], P < 0.001 |

## F. DocRED, all dev documents: no schema vs full schema

998 documents, 19366 gold mentions after collapse, mean gold length 1.94 words.

| Model | Prompt | Mentions | Distinct labels | Share in schema (tier 1) | Labelled 'concept' | Mean words | Det exact P/R/F1 | Det fuzzy P/R/F1 | Det lenient P/R/F1 | Conf fuzzy F1 | Type acc. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | no_schema | 23679 | 361 | 0.536 | 1399 | 2.16 | 0.662 / 0.809 / 0.728 | 0.709 / 0.867 / 0.780 | 0.761 / 0.930 / 0.837 | 0.449 | 0.575 |
| Qwen3.8-27B | full_schema | 21646 | 6 | 1.000 | 0 | 1.97 | 0.763 / 0.853 / 0.805 | 0.808 / 0.903 / 0.853 | 0.834 / 0.932 / 0.880 | 0.785 | 0.920 |
| gpt-oss-120b | no_schema | 22699 | 610 | 0.476 | 2003 | 2.32 | 0.612 / 0.718 / 0.661 | 0.669 / 0.784 / 0.722 | 0.760 / 0.891 / 0.820 | 0.385 | 0.533 |
| gpt-oss-120b | full_schema | 19384 | 8 | 1.000 | 0 | 2.01 | 0.779 / 0.780 / 0.779 | 0.830 / 0.831 / 0.831 | 0.867 / 0.868 / 0.868 | 0.760 | 0.915 |

| Full minus none | Qwen3.8-27B | gpt-oss-120b |
|---|---|---|
| detection exact | +0.077 [+0.069, +0.085], P < 0.001 | +0.119 [+0.110, +0.127], P < 0.001 |
| detection fuzzy | +0.072 [+0.065, +0.080], P < 0.001 | +0.109 [+0.101, +0.117], P < 0.001 |
| detection lenient | +0.043 [+0.037, +0.050], P < 0.001 | +0.047 [+0.041, +0.053], P < 0.001 |
| conformance exact | +0.315 [+0.304, +0.326], P < 0.001 | +0.354 [+0.343, +0.364], P < 0.001 |
| conformance fuzzy | +0.336 [+0.325, +0.348], P < 0.001 | +0.375 [+0.363, +0.386], P < 0.001 |
| conf_minus_det_fuzzy | +0.264 [+0.252, +0.276], P < 0.001 | +0.266 [+0.254, +0.278], P < 0.001 |

## G. Main prompt against the strongest trained extractor, eight label sets

| Label set | Model | Empty units | Det fuzzy F1 | Conf fuzzy F1 | Margin detection exact | Margin detection fuzzy | Margin detection lenient | Margin conformance exact | Margin conformance fuzzy |
|---|---|---|---|---|---|---|---|---|---|
| scierc | Qwen3.8-27B | 0 | 0.664 | 0.498 | +0.105 [+0.081, +0.128] P < 0.001 | +0.107 [+0.082, +0.133] P < 0.001 | +0.078 [+0.059, +0.096] P < 0.001 | +0.110 [+0.078, +0.143] P < 0.001 | +0.117 [+0.085, +0.149] P < 0.001 |
| scierc | gpt-oss-120b | 0 | 0.640 | 0.473 | +0.056 [+0.025, +0.086] P < 0.001 | +0.082 [+0.054, +0.110] P < 0.001 | +0.037 [+0.015, +0.061] P 0.002 | +0.068 [+0.034, +0.104] P < 0.001 | +0.092 [+0.059, +0.128] P < 0.001 |
| docred | Qwen3.8-27B | 0 | 0.859 | 0.778 | +0.084 [+0.077, +0.091] P < 0.001 | +0.076 [+0.069, +0.082] P < 0.001 | +0.048 [+0.044, +0.052] P < 0.001 | +0.061 [+0.053, +0.069] P < 0.001 | +0.062 [+0.055, +0.071] P < 0.001 |
| docred | gpt-oss-120b | 0 | 0.832 | 0.742 | +0.051 [+0.044, +0.059] P < 0.001 | +0.048 [+0.041, +0.055] P < 0.001 | +0.027 [+0.023, +0.032] P < 0.001 | +0.022 [+0.014, +0.030] P < 0.001 | +0.027 [+0.019, +0.035] P < 0.001 |
| genia | Qwen3.8-27B | 0 | 0.683 | 0.659 | +0.017 [+0.007, +0.026] P < 0.001 | +0.012 [+0.003, +0.022] P 0.009 | +0.035 [+0.029, +0.041] P < 0.001 | +0.070 [+0.060, +0.080] P < 0.001 | +0.069 [+0.059, +0.079] P < 0.001 |
| genia | gpt-oss-120b | 0 | 0.655 | 0.628 | -0.024 [-0.034, -0.014] P < 0.001 | -0.015 [-0.025, -0.006] P 0.001 | +0.008 [+0.001, +0.014] P 0.020 | +0.026 [+0.016, +0.037] P < 0.001 | +0.038 [+0.028, +0.048] P < 0.001 |
| crossner_ai | Qwen3.8-27B | 0 | 0.875 | 0.728 | +0.116 [+0.093, +0.140] P < 0.001 | +0.111 [+0.089, +0.133] P < 0.001 | +0.093 [+0.074, +0.113] P < 0.001 | +0.187 [+0.153, +0.220] P < 0.001 | +0.171 [+0.138, +0.202] P < 0.001 |
| crossner_ai | gpt-oss-120b | 0 | 0.854 | 0.670 | +0.082 [+0.058, +0.107] P < 0.001 | +0.090 [+0.068, +0.113] P < 0.001 | +0.065 [+0.045, +0.087] P < 0.001 | +0.121 [+0.085, +0.157] P < 0.001 | +0.112 [+0.078, +0.147] P < 0.001 |
| crossner_literature | Qwen3.8-27B | 0 | 0.901 | 0.785 | +0.086 [+0.071, +0.103] P < 0.001 | +0.089 [+0.075, +0.104] P < 0.001 | +0.062 [+0.051, +0.074] P < 0.001 | +0.198 [+0.172, +0.224] P < 0.001 | +0.205 [+0.179, +0.230] P < 0.001 |
| crossner_literature | gpt-oss-120b | 0 | 0.863 | 0.657 | +0.038 [+0.019, +0.057] P < 0.001 | +0.051 [+0.035, +0.068] P < 0.001 | +0.017 [+0.001, +0.033] P 0.036 | +0.064 [+0.038, +0.090] P < 0.001 | +0.076 [+0.052, +0.100] P < 0.001 |
| crossner_music | Qwen3.8-27B | 0 | 0.943 | 0.885 | +0.078 [+0.064, +0.094] P < 0.001 | +0.069 [+0.056, +0.082] P < 0.001 | +0.052 [+0.043, +0.062] P < 0.001 | +0.132 [+0.113, +0.152] P < 0.001 | +0.125 [+0.106, +0.143] P < 0.001 |
| crossner_music | gpt-oss-120b | 0 | 0.923 | 0.843 | +0.051 [+0.036, +0.065] P < 0.001 | +0.049 [+0.037, +0.062] P < 0.001 | +0.029 [+0.019, +0.040] P < 0.001 | +0.085 [+0.065, +0.105] P < 0.001 | +0.083 [+0.063, +0.102] P < 0.001 |
| crossner_politics | Qwen3.8-27B | 0 | 0.921 | 0.847 | +0.106 [+0.093, +0.119] P < 0.001 | +0.100 [+0.089, +0.111] P < 0.001 | +0.074 [+0.066, +0.083] P < 0.001 | +0.145 [+0.129, +0.163] P < 0.001 | +0.142 [+0.126, +0.158] P < 0.001 |
| crossner_politics | gpt-oss-120b | 0 | 0.878 | 0.788 | +0.043 [+0.029, +0.058] P < 0.001 | +0.057 [+0.047, +0.067] P < 0.001 | +0.035 [+0.027, +0.044] P < 0.001 | +0.069 [+0.050, +0.089] P < 0.001 | +0.082 [+0.066, +0.100] P < 0.001 |
| crossner_science | Qwen3.8-27B | 0 | 0.903 | 0.804 | +0.105 [+0.089, +0.121] P < 0.001 | +0.099 [+0.084, +0.115] P < 0.001 | +0.076 [+0.065, +0.087] P < 0.001 | +0.176 [+0.148, +0.203] P < 0.001 | +0.176 [+0.147, +0.202] P < 0.001 |
| crossner_science | gpt-oss-120b | 0 | 0.857 | 0.750 | +0.047 [+0.028, +0.066] P < 0.001 | +0.054 [+0.036, +0.070] P < 0.001 | +0.036 [+0.022, +0.050] P < 0.001 | +0.113 [+0.082, +0.142] P < 0.001 | +0.122 [+0.093, +0.150] P < 0.001 |

| Label set | Units | Gold (collapsed) | Strongest, det fuzzy | Strongest, conf fuzzy |
|---|---|---|---|---|
| scierc | 100 | 1509 | NuNER Zero @ 0.01 (0.558) | GLiNER2 (descriptions) @ 0.2 (0.381) |
| docred | 998 | 19366 | spaCy @ - (0.784) | GLiNER2 (descriptions) @ 0.5 (0.716) |
| genia | 3856 | 8373 | GLiNER-large @ 0.3 (0.671) | GLiNER-large @ 0.4 (0.590) |
| crossner_ai | 350 | 1521 | GLiNER2 @ 0.7 (0.764) | GLiNER-large @ 0.6 (0.557) |
| crossner_literature | 400 | 2099 | GLiNER-large @ 0.5 (0.811) | GLiNER-large @ 0.7 (0.581) |
| crossner_music | 380 | 2640 | GLiNER-large @ 0.5 (0.874) | GLiNER-large @ 0.65 (0.760) |
| crossner_politics | 541 | 3409 | GLiNER2 @ 0.7 (0.821) | GLiNER2 @ 0.8 (0.705) |
| crossner_science | 450 | 2478 | GLiNER-large @ 0.65 (0.804) | GLiNER-large @ 0.7 (0.628) |

## H. SciERC: every system at its best threshold (best by detection fuzzy), plus token-offset F1

| System | Threshold | Mentions | detection exact | detection fuzzy | detection lenient | conformance exact | conformance fuzzy | Offsets, first occurrence | Offsets, every occurrence |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B (main prompt) | - | 1525 | 0.628 | 0.664 | 0.800 | 0.475 | 0.498 | 0.595 | 0.608 |
| gpt-oss-120b (main prompt) | - | 1328 | 0.579 | 0.640 | 0.759 | 0.433 | 0.473 | 0.564 | 0.578 |
| GLiNER-large | 0.01 | 2176 | 0.439 | 0.502 | 0.697 | 0.183 | 0.209 | 0.421 (@0.02) | 0.448 |
| NuNER Zero | 0.01 | 2324 | 0.517 | 0.558 | 0.708 | 0.185 | 0.204 | 0.479 (@0.01) | 0.485 |
| GLiNER2 | 0.2 | 1760 | 0.522 | 0.556 | 0.722 | 0.274 | 0.289 | 0.489 (@0.1) | 0.495 |
| GLiNER2 (descriptions) | 0.05 | 2045 | 0.519 | 0.552 | 0.699 | 0.352 | 0.371 | 0.476 (@0.05) | 0.497 |
| spaCy | - | 266 | 0.041 | 0.050 | 0.163 | - | - | 0.027 (@-) | 0.051 |
| GoLLIE-7B (matched) | - | 283 | 0.166 | 0.193 | 0.298 | 0.104 | 0.124 | 0.140 (@-) | 0.194 |
| GoLLIE-7B (rich) | - | 333 | 0.195 | 0.225 | 0.341 | 0.112 | 0.131 | 0.166 (@-) | 0.217 |
| Llama-3.1-8B | - | 1301 | 0.530 | 0.579 | 0.695 | 0.325 | 0.355 | 0.518 | 0.534 |
| gpt-oss-120b, low effort | - | 1038 | 0.519 | 0.577 | 0.683 | 0.377 | 0.422 | 0.508 | 0.524 |

Smaller and cheaper settings against the strongest extractor (SciERC):
| System | Margin det exact | Margin det lenient | Margin conf fuzzy |
|---|---|---|---|
| Llama-3.1-8B | +0.007 [-0.020, +0.035], P 0.590 | -0.027 [-0.049, -0.003], P 0.030 | -0.025 [-0.059, +0.010], P 0.152 |
| gpt-oss-120b, low effort | -0.004 [-0.040, +0.031], P 0.827 | -0.039 [-0.065, -0.012], P 0.004 | +0.041 [+0.003, +0.080], P 0.037 |

## I. Matched inputs on SciERC (margins over the best extractor given the same information)

| Comparison | Score | Extractor | Qwen3.8-27B | gpt-oss-120b |
|---|---|---|---|---|
| names_only_vs_names_extractors | detection exact | GLiNER2 @ 0.1 (0.523) | 0.597: +0.074 [+0.053, +0.095], P < 0.001 | 0.551: +0.028 [+0.000, +0.056], P 0.048 |
| names_only_vs_names_extractors | detection fuzzy | NuNER Zero @ 0.01 (0.558) | 0.635: +0.077 [+0.056, +0.099], P < 0.001 | 0.611: +0.053 [+0.026, +0.081], P < 0.001 |
| names_only_vs_names_extractors | conformance fuzzy | GLiNER2 @ 0.3 (0.298) | 0.446: +0.148 [+0.116, +0.180], P < 0.001 | 0.410: +0.112 [+0.080, +0.145], P < 0.001 |
| full_schema_vs_gliner2_definitions | detection exact | GLiNER2 (descriptions) @ 0.05 (0.519) | 0.624: +0.105 [+0.079, +0.133], P < 0.001 | 0.551: +0.032 [+0.000, +0.064], P 0.047 |
| full_schema_vs_gliner2_definitions | detection fuzzy | GLiNER2 (descriptions) @ 0.05 (0.552) | 0.662: +0.110 [+0.084, +0.137], P < 0.001 | 0.613: +0.061 [+0.032, +0.092], P < 0.001 |
| full_schema_vs_gliner2_definitions | conformance fuzzy | GLiNER2 (descriptions) @ 0.2 (0.381) | 0.489: +0.108 [+0.077, +0.140], P < 0.001 | 0.423: +0.042 [+0.007, +0.079], P 0.012 |
| names_only_vs_gliner2_definitions | detection exact | GLiNER2 (descriptions) @ 0.05 (0.519) | 0.597: +0.078 [+0.054, +0.102], P < 0.001 | 0.551: +0.032 [+0.002, +0.063], P 0.032 |
| names_only_vs_gliner2_definitions | detection fuzzy | GLiNER2 (descriptions) @ 0.05 (0.552) | 0.635: +0.083 [+0.059, +0.108], P < 0.001 | 0.611: +0.059 [+0.029, +0.091], P < 0.001 |
| names_only_vs_gliner2_definitions | conformance fuzzy | GLiNER2 (descriptions) @ 0.2 (0.381) | 0.446: +0.065 [+0.033, +0.099], P < 0.001 | 0.410: +0.030 [-0.005, +0.067], P 0.104 |

| Label set | GLiNER2 names, best conf fuzzy | GLiNER2 with definitions | Gain |
|---|---|---|---|
| scierc | 0.298 @ 0.3 | 0.381 @ 0.2 | +0.082 |
| docred | 0.631 @ 0.4 | 0.716 @ 0.5 | +0.084 |
| genia | 0.466 @ 0.6 | 0.524 @ 0.4 | +0.058 |

## J. Type accuracy given detection, by gold type (fuzzy)

### scierc (strongest by conformance: GLiNER2 (descriptions) @ 0.2)
| Gold type | Gold | Qwen3.8-27B | gpt-oss-120b | GLiNER2 (descriptions) @ 0.2 | NuNER Zero @ 0.1 | GLiNER-large @ 0.1 |
|---|---|---|---|---|---|---|
| Generic | 194 | 0.804 (56) | 0.583 (36) | 0.684 (76) | 0.086 (58) | 0.244 (45) |
| Material | 147 | 0.620 (100) | 0.795 (88) | 0.930 (71) | 0.068 (44) | 0.000 (26) |
| Method | 386 | 0.708 (291) | 0.699 (292) | 0.804 (250) | 0.801 (206) | 0.740 (192) |
| Metric | 67 | 0.706 (51) | 0.646 (48) | 0.784 (37) | 0.780 (41) | 0.780 (41) |
| OtherScientificTerm | 470 | 0.834 (349) | 0.845 (290) | 0.593 (167) | 0.031 (127) | 0.195 (123) |
| Task | 245 | 0.714 (161) | 0.649 (154) | 0.667 (129) | 0.896 (144) | 0.735 (113) |

### docred (strongest by conformance: GLiNER2 (descriptions) @ 0.5)
| Gold type | Gold | Qwen3.8-27B | gpt-oss-120b | GLiNER2 (descriptions) @ 0.5 | GLiNER-large @ 0.3 | spaCy @ - |
|---|---|---|---|---|---|---|
| LOC | 5746 | 0.812 (5296) | 0.806 (4921) | 0.919 (4355) | 0.942 (3991) | 0.698 (5287) |
| MISC | 3001 | 0.947 (2666) | 0.843 (2534) | 0.704 (1649) | 0.444 (761) | 0.411 (1835) |
| NUM | 1217 | 0.986 (1031) | 0.985 (780) | 0.984 (919) | 0.928 (209) | 0.962 (918) |
| ORG | 2722 | 0.851 (2408) | 0.914 (2311) | 0.937 (2100) | 0.963 (1988) | 0.774 (2231) |
| PER | 3030 | 0.961 (2778) | 0.955 (2742) | 0.963 (2682) | 0.987 (2607) | 0.915 (2798) |
| TIME | 3650 | 0.992 (3171) | 0.975 (3087) | 0.994 (2940) | 0.995 (2858) | 0.962 (2850) |

## K. GENIA: recall by type (fuzzy detection), with and without the cell line paragraph

3856 sentences, 654 with no gold mention. Gold by type: {'protein': 4848, 'cell_type': 1878, 'DNA': 1035, 'cell_line': 494, 'RNA': 118}.

| Model | Prompt | Det fuzzy F1 | Conf fuzzy F1 | Recall by type | Type acc. by type | cell_line recall (newly named lines / other) |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | original | 0.683 | 0.659 | DNA 0.742, RNA 0.831, cell_line 0.338, cell_type 0.719, protein 0.790 | DNA 0.898, RNA 0.898, cell_line 0.731, cell_type 0.984, protein 0.983 | other: 163/444; names: 4/50 |
| Qwen3.8-27B | with_paragraph | 0.724 | 0.697 | DNA 0.753, RNA 0.847, cell_line 0.660, cell_type 0.805, protein 0.788 | DNA 0.900, RNA 0.890, cell_line 0.844, cell_type 0.978, protein 0.984 | other: 286/444; names: 40/50 |
| gpt-oss-120b | original | 0.655 | 0.628 | DNA 0.662, RNA 0.788, cell_line 0.342, cell_type 0.704, protein 0.725 | DNA 0.855, RNA 0.871, cell_line 0.686, cell_type 0.981, protein 0.985 | other: 156/444; names: 13/50 |
| gpt-oss-120b | with_paragraph | 0.680 | 0.648 | DNA 0.657, RNA 0.814, cell_line 0.587, cell_type 0.739, protein 0.710 | DNA 0.851, RNA 0.844, cell_line 0.776, cell_type 0.967, protein 0.986 | other: 256/444; names: 34/50 |

Qwen3.8-27B paragraph minus original: detection fuzzy +0.040 [+0.034, +0.047], P < 0.001; conformance fuzzy +0.039 [+0.032, +0.045], P < 0.001.
gpt-oss-120b paragraph minus original: detection fuzzy +0.025 [+0.017, +0.033], P < 0.001; conformance fuzzy +0.020 [+0.013, +0.028], P < 0.001.

## L. Scoring choices

Schema effect (full minus none, conformance fuzzy) under four label maps:

| Label map | Qwen3.8-27B SciERC | Qwen3.8-27B DocRED | gpt-oss-120b SciERC | gpt-oss-120b DocRED |
|---|---|---|---|---|
| tier1 | +0.354 | +0.336 | +0.310 | +0.375 |
| tier0 | +0.354 | +0.733 | +0.310 | +0.738 |
| tier2 | +0.300 | +0.212 | +0.153 | +0.243 |
| raw | +0.311 | +0.733 | +0.292 | +0.738 |

SciERC exact detection margin under four conventions for repeated mentions (gold has 1685 occurrences):

| Convention | Qwen3.8-27B | gpt-oss-120b |
|---|---|---|
| both collapsed | +0.105 over GLiNER2 @ 0.1 | +0.056 over GLiNER2 @ 0.1 |
| gold collapsed only | +0.144 over NuNER Zero @ 0.01 | +0.096 over NuNER Zero @ 0.01 |
| predictions collapsed only | +0.094 over GLiNER2 @ 0.1 | +0.046 over GLiNER2 @ 0.1 |
| neither collapsed | +0.082 over NuNER Zero @ 0.01 | +0.034 over NuNER Zero @ 0.01 |

GLiNER-large at its library default threshold (0.5), SciERC exact detection:
| Model | GLiNER-large F1 | Margin |
|---|---|---|
| Qwen3.8-27B | 0.192 | +0.435 [+0.399, +0.471], P < 0.001 |
| gpt-oss-120b | 0.192 | +0.386 [+0.348, +0.422], P < 0.001 |

DocRED with every surface form of each entity as gold (21254 gold strings after collapse):
| Score | Qwen3.8-27B | gpt-oss-120b |
|---|---|---|
| detection exact | GLiNER2 (descriptions) @ 0.3: +0.088 [+0.081, +0.095], P < 0.001 | GLiNER2 (descriptions) @ 0.3: +0.058 [+0.051, +0.065], P < 0.001 |
| detection fuzzy | spaCy @ -: +0.052 [+0.045, +0.058], P < 0.001 | spaCy @ -: +0.027 [+0.020, +0.034], P < 0.001 |
| conformance fuzzy | GLiNER2 (descriptions) @ 0.5: +0.069 [+0.061, +0.077], P < 0.001 | GLiNER2 (descriptions) @ 0.5: +0.035 [+0.027, +0.043], P < 0.001 |

## M. Grounding: predicted strings found verbatim in the text

| Label set | Gold strings | Gold share not in text | Qwen3.8-27B | gpt-oss-120b |
|---|---|---|---|---|
| scierc | 1509 | 0.000 | 1525: 1.000, 0 correct but not in text | 1328: 0.968, 0 correct but not in text |
| docred | 19528 | 0.026 | 21028: 0.999, 1 correct but not in text | 20019: 0.992, 9 correct but not in text |
| genia | 8662 | 0.000 | 9856: 0.999, 0 correct but not in text | 9314: 0.982, 0 correct but not in text |
| crossner_ai | 1540 | 0.000 | 1460: 0.999, 0 correct but not in text | 1434: 0.980, 0 correct but not in text |
| crossner_literature | 2130 | 0.000 | 1965: 0.999, 0 correct but not in text | 1912: 0.970, 0 correct but not in text |
| crossner_music | 2678 | 0.000 | 2628: 0.999, 0 correct but not in text | 2591: 0.986, 0 correct but not in text |
| crossner_politics | 3482 | 0.000 | 3565: 0.999, 0 correct but not in text | 3637: 0.992, 0 correct but not in text |
| crossner_science | 2536 | 0.000 | 2376: 1.000, 0 correct but not in text | 2332: 0.982, 0 correct but not in text |
| total |  |  | 44403: 0.999 to 1.000, 1 | 42567: 0.968 to 0.992, 9 |

## N. SciERC margins without the documents that contain the span-rule illustration

Documents left out: [0, 85]; 98 kept.

| Margin | Qwen3.8-27B | gpt-oss-120b |
|---|---|---|
| detection exact | +0.108 [+0.084, +0.131], P < 0.001 | +0.059 [+0.028, +0.089], P < 0.001 |
| detection fuzzy | +0.108 [+0.082, +0.134], P < 0.001 | +0.085 [+0.057, +0.114], P < 0.001 |
| detection lenient | +0.079 [+0.060, +0.098], P < 0.001 | +0.039 [+0.015, +0.062], P 0.001 |
| conformance exact | +0.116 [+0.085, +0.149], P < 0.001 | +0.068 [+0.032, +0.104], P < 0.001 |
| conformance fuzzy | +0.122 [+0.091, +0.154], P < 0.001 | +0.093 [+0.059, +0.128], P < 0.001 |

## O. Decoding variance: three runs of the SciERC main prompt (sample SD of F1)

| Model | Score | Three runs | SD |
|---|---|---|---|
| Qwen3.8-27B | detection exact | 0.628, 0.637, 0.627 | 0.0055 (range 0.010) |
| Qwen3.8-27B | detection fuzzy | 0.664, 0.674, 0.668 | 0.0048 (range 0.009) |
| Qwen3.8-27B | detection lenient | 0.800, 0.809, 0.805 | 0.0049 (range 0.010) |
| Qwen3.8-27B | conformance exact | 0.475, 0.481, 0.482 | 0.0039 (range 0.007) |
| Qwen3.8-27B | conformance fuzzy | 0.498, 0.509, 0.507 | 0.0060 (range 0.011) |
| gpt-oss-120b | detection exact | 0.579, 0.577, 0.574 | 0.0022 (range 0.004) |
| gpt-oss-120b | detection fuzzy | 0.640, 0.632, 0.632 | 0.0049 (range 0.009) |
| gpt-oss-120b | detection lenient | 0.759, 0.750, 0.756 | 0.0048 (range 0.009) |
| gpt-oss-120b | conformance exact | 0.433, 0.428, 0.429 | 0.0024 (range 0.005) |
| gpt-oss-120b | conformance fuzzy | 0.473, 0.464, 0.467 | 0.0044 (range 0.009) |

## Q. Proper names, threshold grid edges, DocRED main prompt labels

Share of gold mentions written as proper names (all alphabetic tokens capitalised; mentions at a sentence start left out):

| Label set | Proper name share | Mentions counted | Gold spans |
|---|---|---|---|
| scierc | 0.049 | 1622 | 1685 |
| docred | 0.799 | 24180 | 26141 |
| genia | 0.322 | 8239 | 8662 |
| crossner_ai | 0.524 | 1466 | 1540 |
| crossner_literature | 0.857 | 1995 | 2130 |
| crossner_music | 0.817 | 2564 | 2678 |
| crossner_politics | 0.797 | 3386 | 3482 |
| crossner_science | 0.795 | 2427 | 2536 |

Best thresholds that fall at an edge of their grid (all others fall inside):

| Label set | Extractor | Score | Best | Grid | Values |
|---|---|---|---|---|---|
| genia | GLiNER-large | conf_exact | 0.5 | 0.1 to 0.5 | 5 |
| crossner_ai | GLiNER2 | conf_exact | 0.9 | 0.1 to 0.9 | 9 |
| crossner_ai | GLiNER2 | conf_fuzzy | 0.9 | 0.1 to 0.9 | 9 |
| crossner_science | GLiNER2 | conf_exact | 0.9 | 0.1 to 0.9 | 9 |
| crossner_science | GLiNER2 | conf_fuzzy | 0.9 | 0.1 to 0.9 | 9 |

Grid sizes: GLiNER-large 4, GLiNER-large 5, GLiNER-large 12, GLiNER-large 14, GLiNER2 9, GLiNER2 (descriptions) 9, NuNER Zero 9.

DocRED main prompt labels:

| Model | Distinct labels | Share in schema (tier 1) | Top labels |
|---|---|---|---|
| Qwen3.8-27B | 6 | 1.000 | loc 4884, misc 4841, time 3626, per 2961, org 2740, num 1976 |
| gpt-oss-120b | 7 | 1.000 | loc 4503, misc 4099, org 3601, time 3492, per 3014, num 1307, concept 3 |

## R. Review round 1 checks (all from stored replies)

Oracle label map: each no schema label mapped to the gold type it most often aligns with (fuzzy). In sample = map fitted on all units; cross fitted = each unit scored with a map fitted on the other units. Conformance fuzzy F1.

| Model | Set | Full | None, tier 1 | None, oracle | None, oracle cross fitted | Type acc none oracle | Type acc full | Full minus none oracle | Full minus none cross fitted | Names only |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | scierc | 0.489 | 0.135 | 0.462 | 0.435 | 0.721 | 0.738 | +0.027 [+0.002, +0.050], P 0.029 | +0.053 [+0.029, +0.078], P < 0.001 | 0.446 |
| Qwen3.8-27B | docred | 0.785 | 0.449 | 0.744 | 0.730 | 0.953 | 0.920 | +0.041 [+0.032, +0.050], P < 0.001 | +0.055 [+0.046, +0.064], P < 0.001 | - |
| gpt-oss-120b | scierc | 0.423 | 0.113 | 0.466 | 0.427 | 0.758 | 0.689 | -0.043 [-0.074, -0.014], P 0.002 | -0.005 [-0.037, +0.025], P 0.774 | 0.410 |
| gpt-oss-120b | docred | 0.760 | 0.385 | 0.682 | 0.667 | 0.944 | 0.915 | +0.078 [+0.069, +0.087], P < 0.001 | +0.093 [+0.084, +0.102], P < 0.001 | - |

Qwen3.8-27B: no schema distinct labels {'as_written': 88, 'squashed': 86, 'tier1': 86}; top oracle map (SciERC) technicalterm->otherscientificterm (377), method->method (199), concept->otherscientificterm (98), system->method (65), task->task (55), metric->metric (33), data->material (30), model->method (23).
Qwen3.8-27B: predictions aligned with deleted-type gold (811 mentions): full schema 602 of 2009 predictions, three type 120 of 867.
Qwen3.8-27B: GENIA paragraph effect without the 57 gold strings naming U937, THP-1, K562 or HL-60 (and predictions naming them): detection +0.036 [+0.030, +0.042], P < 0.001; conformance +0.035 [+0.029, +0.041], P < 0.001.
Qwen3.8-27B: DocRED schema effect with every name as gold: det exact +0.071 [+0.064, +0.079], P < 0.001; det fuzzy +0.066 [+0.059, +0.074], P < 0.001; det lenient +0.035 [+0.029, +0.042], P < 0.001; conf fuzzy +0.335 [+0.323, +0.346], P < 0.001; precision 0.780 -> 0.880, recall 0.869 -> 0.896.
Qwen3.8-27B: SciERC exact detection margin over GLiNER-large at its best threshold 0.01 (F1 0.439): +0.188 [+0.160, +0.217], P < 0.001.

gpt-oss-120b: no schema distinct labels {'as_written': 128, 'squashed': 118, 'tier1': 118}; top oracle map (SciERC) concept->otherscientificterm (272), method->method (155), technicalterm->otherscientificterm (67), system->method (43), task->task (32), dataset->material (22), metric->metric (22), model->method (19).
gpt-oss-120b: predictions aligned with deleted-type gold (811 mentions): full schema 378 of 1198 predictions, three type 74 of 577.
gpt-oss-120b: GENIA paragraph effect without the 57 gold strings naming U937, THP-1, K562 or HL-60 (and predictions naming them): detection +0.022 [+0.015, +0.030], P < 0.001; conformance +0.018 [+0.010, +0.026], P < 0.001.
gpt-oss-120b: DocRED schema effect with every name as gold: det exact +0.117 [+0.109, +0.125], P < 0.001; det fuzzy +0.106 [+0.098, +0.114], P < 0.001; det lenient +0.043 [+0.037, +0.049], P < 0.001; conf fuzzy +0.375 [+0.363, +0.386], P < 0.001; precision 0.715 -> 0.885, recall 0.764 -> 0.807.
gpt-oss-120b: SciERC exact detection margin over GLiNER-large at its best threshold 0.01 (F1 0.439): +0.140 [+0.109, +0.170], P < 0.001.

Main model, units whose first usable reply needed a new request for a reason on the model side (cut off at the token limit, empty, or no JSON); server errors are not counted:

| Run | Units | Requested again | Of these cut off | Share |
|---|---|---|---|---|
| crossner/ai | 350 | 1 | 0 | 0.3% |
| crossner/literature | 400 | 0 | 0 | 0.0% |
| crossner/music | 380 | 2 | 1 | 0.5% |
| crossner/politics | 541 | 2 | 1 | 0.4% |
| crossner/science | 450 | 0 | 0 | 0.0% |
| docred/full_schema | 998 | 218 | 185 | 21.8% |
| docred/main | 998 | 487 | 481 | 48.8% |
| docred/no_schema | 998 | 135 | 104 | 13.5% |
| genia/cellline | 3856 | 14 | 4 | 0.4% |
| genia/main | 3856 | 7 | 3 | 0.2% |
| scierc/enum_full_schema | 100 | 18 | 16 | 18.0% |
| scierc/enum_no_schema | 100 | 6 | 5 | 6.0% |
| scierc/full_schema | 100 | 12 | 11 | 12.0% |
| scierc/main | 100 | 22 | 22 | 22.0% |
| scierc/main_rep1 | 100 | 15 | 15 | 15.0% |
| scierc/main_rep2 | 100 | 21 | 21 | 21.0% |
| scierc/names_only | 100 | 1 | 1 | 1.0% |
| scierc/no_schema | 100 | 3 | 2 | 3.0% |
| scierc/restricted | 100 | 2 | 2 | 2.0% |

Total: 966 of 13727 units (7.0%).

## P. Multiple comparisons (Bonferroni over the main text family)

Qwen3.8-27B: 29 tests; Bonferroni level 0.05/29 = 0.00172. 26 intervals exclude zero; the largest P among them is 0.0156; 23 of them also pass the Bonferroni level.
gpt-oss-120b: 29 tests; Bonferroni level 0.05/29 = 0.00172. 23 intervals exclude zero; the largest P among them is 0.0012; 23 of them also pass the Bonferroni level.

## S. Review round 2 checks

### Prompt strings removed, scierc: 56 of 1509 gold removed (accuracy, approach, bleu, framework, machine translation, model, morphological analysis, precision, recall, regularization, system)
| Model | Comparison | Extractor | Ours | Extractor F1 | Difference |
|---|---|---|---|---|---|
| Qwen3.8-27B | margin_det_fuzzy | GLiNER2 at 0.2 | 0.666 | 0.558 | +0.108 [+0.085, +0.131], P < 0.001 |
| Qwen3.8-27B | margin_conf_fuzzy | GLiNER2 (descriptions) at 0.2 | 0.494 | 0.367 | +0.127 [+0.094, +0.160], P < 0.001 |
| Qwen3.8-27B | full_schema-no_schema det_fuzzy |  |  |  | +0.010 [-0.006, +0.027], P 0.224 |
| Qwen3.8-27B | full_schema-no_schema conf_fuzzy |  |  |  | +0.344 [+0.315, +0.372], P < 0.001 |
| Qwen3.8-27B | names_only-no_schema det_fuzzy |  |  |  | -0.010 [-0.029, +0.006], P 0.237 |
| Qwen3.8-27B | names_only-no_schema conf_fuzzy |  |  |  | +0.309 [+0.278, +0.338], P < 0.001 |
| Qwen3.8-27B | full_schema-names_only det_fuzzy |  |  |  | +0.021 [+0.001, +0.040], P 0.040 |
| Qwen3.8-27B | full_schema-names_only conf_fuzzy |  |  |  | +0.035 [+0.011, +0.058], P 0.002 |
| gpt-oss-120b | margin_det_fuzzy | GLiNER2 at 0.2 | 0.642 | 0.558 | +0.085 [+0.058, +0.111], P < 0.001 |
| gpt-oss-120b | margin_conf_fuzzy | GLiNER2 (descriptions) at 0.2 | 0.471 | 0.367 | +0.103 [+0.068, +0.140], P < 0.001 |
| gpt-oss-120b | full_schema-no_schema det_fuzzy |  |  |  | -0.009 [-0.033, +0.015], P 0.418 |
| gpt-oss-120b | full_schema-no_schema conf_fuzzy |  |  |  | +0.305 [+0.275, +0.333], P < 0.001 |
| gpt-oss-120b | names_only-no_schema det_fuzzy |  |  |  | -0.006 [-0.028, +0.015], P 0.586 |
| gpt-oss-120b | names_only-no_schema conf_fuzzy |  |  |  | +0.300 [+0.270, +0.329], P < 0.001 |
| gpt-oss-120b | full_schema-names_only det_fuzzy |  |  |  | -0.004 [-0.022, +0.015], P 0.710 |
| gpt-oss-120b | full_schema-names_only conf_fuzzy |  |  |  | +0.005 [-0.021, +0.031], P 0.701 |

### Prompt strings removed, docred: 50 of 19366 gold removed (1957, 1994, danish, twelve)
| Model | Comparison | Extractor | Ours | Extractor F1 | Difference |
|---|---|---|---|---|---|
| Qwen3.8-27B | margin_det_fuzzy | spaCy at - | 0.859 | 0.783 | +0.076 [+0.069, +0.082], P < 0.001 |
| Qwen3.8-27B | margin_conf_fuzzy | GLiNER2 (descriptions) at 0.5 | 0.778 | 0.715 | +0.063 [+0.055, +0.071], P < 0.001 |
| Qwen3.8-27B | full_schema-no_schema det_fuzzy |  |  |  | +0.072 [+0.065, +0.080], P < 0.001 |
| Qwen3.8-27B | full_schema-no_schema conf_fuzzy |  |  |  | +0.336 [+0.324, +0.347], P < 0.001 |
| gpt-oss-120b | margin_det_fuzzy | spaCy at - | 0.832 | 0.783 | +0.048 [+0.041, +0.055], P < 0.001 |
| gpt-oss-120b | margin_conf_fuzzy | GLiNER2 (descriptions) at 0.5 | 0.742 | 0.715 | +0.027 [+0.019, +0.035], P < 0.001 |
| gpt-oss-120b | full_schema-no_schema det_fuzzy |  |  |  | +0.109 [+0.101, +0.116], P < 0.001 |
| gpt-oss-120b | full_schema-no_schema conf_fuzzy |  |  |  | +0.374 [+0.363, +0.386], P < 0.001 |

### GENIA paragraph gain without all new names (391 gold removed)
| Model | Score | Value |
|---|---|---|
| Qwen3.8-27B | det_fuzzy | +0.035 [+0.029, +0.041], P < 0.001 |
| Qwen3.8-27B | conf_fuzzy | +0.034 [+0.028, +0.040], P < 0.001 |
| Qwen3.8-27B | extra found by type | {'protein': -7, 'cell_type': 160, 'DNA': 11, 'cell_line': 159, 'RNA': 2} |
| Qwen3.8-27B | extra typed by type | {'protein': -4, 'cell_type': 149, 'DNA': 11, 'cell_line': 153, 'RNA': 1} |
| gpt-oss-120b | det_fuzzy | +0.021 [+0.014, +0.029], P < 0.001 |
| gpt-oss-120b | conf_fuzzy | +0.017 [+0.010, +0.025], P < 0.001 |
| gpt-oss-120b | extra found by type | {'protein': -72, 'cell_type': 64, 'DNA': -5, 'cell_line': 121, 'RNA': 3} |
| gpt-oss-120b | extra typed by type | {'protein': -68, 'cell_type': 43, 'DNA': -7, 'cell_line': 109, 'RNA': 0} |

### No schema labels that are words of the no schema prompt
| Model | Label set | Labels | Prompt words | By word | Trivial floor |
|---|---|---|---|---|---|
| Qwen3.8-27B | scierc | 1775 | 69.7% | {'concept': 237, 'location': 3, 'method': 271, 'organization': 5, 'person': 26, 'system': 81, 'technicalterm': 610, 'thing': 4} | 0.233 (all to otherscientificterm) |
| Qwen3.8-27B | docred | 23679 | 52.8% | {'concept': 1392, 'location': 4615, 'method': 3, 'organization': 2826, 'person': 3563, 'system': 12, 'technicalterm': 0, 'thing': 84} | 0.236 (all to loc) |
| gpt-oss-120b | scierc | 1341 | 58.6% | {'concept': 433, 'location': 0, 'method': 194, 'organization': 3, 'person': 13, 'system': 48, 'technicalterm': 95, 'thing': 0} | 0.213 (all to otherscientificterm) |
| gpt-oss-120b | docred | 22699 | 53.4% | {'concept': 2000, 'location': 3985, 'method': 1, 'organization': 3102, 'person': 3031, 'system': 6, 'technicalterm': 0, 'thing': 0} | 0.212 (all to loc) |

### Qwen3.8-27B: contrasts on units with no second request under either prompt
| Contrast | Units | Detection fuzzy | Conformance fuzzy |
|---|---|---|---|
| scierc full_schema-no_schema | 87 | +0.020 [+0.001, +0.038], P 0.034 | +0.361 [+0.329, +0.393], P < 0.001 |
| scierc names_only-no_schema | 96 | -0.006 [-0.024, +0.012], P 0.516 | +0.309 [+0.279, +0.339], P < 0.001 |
| scierc full_schema-names_only | 87 | +0.036 [+0.018, +0.055], P < 0.001 | +0.048 [+0.026, +0.074], P < 0.001 |
| docred full_schema-no_schema | 698 | +0.070 [+0.061, +0.079], P < 0.001 | +0.335 [+0.321, +0.350], P < 0.001 |

gpt-oss-120b replies with no entities sent once more: 45 ({'g1/crossner_ai': 4, 'g1/crossner_science': 2, 'g1/docred_abl_no_schema': 2, 'g1/docred_main': 1, 'g1/scierc_low': 4, 'g1/scierc_main': 5, 'g1/scierc_names_only': 1, 'g1/scierc_rep1': 4, 'g1/scierc_rep2': 3, 'g1/scierc_restricted': 4, 'g2/scierc_constrained_full_schema': 15}); empty again: 4.

