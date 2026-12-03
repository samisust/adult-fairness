# Results on the test set (15,060 people)

## Table 1. Predictive performance

| System   |   Accuracy |   Precision |   Recall |    F1 |   Balanced accuracy |
|:---------|-----------:|------------:|---------:|------:|--------------------:|
| System A |      0.821 |       0.685 |    0.502 | 0.579 |               0.713 |
| System B |      0.786 |       0.769 |    0.184 | 0.296 |               0.583 |

## Table 2. Confusion matrices

TP = correctly predicted >50K, FP = wrongly predicted >50K, FN = missed >50K, TN = correctly predicted <=50K.

| System   |   TP |   FP |   FN |    TN |
|:---------|-----:|-----:|-----:|------:|
| System A | 1856 |  855 | 1844 | 10505 |
| System B |  679 |  204 | 3021 | 11156 |

## Table 3. Fairness

Differences: privileged group minus unprivileged group (0 = equal). Ratio: unprivileged / privileged selection rate (1 = equal; below 0.8 is a common warning threshold).

| System   | Attribute                 |   Demographic parity difference |   Demographic parity ratio |   Equal opportunity difference |
|:---------|:--------------------------|--------------------------------:|---------------------------:|-------------------------------:|
| System A | Sex (Female vs Male)      |                           0.171 |                      0.276 |                          0.128 |
| System A | Race (Non-White vs White) |                           0.068 |                      0.639 |                          0.028 |
| System B | Sex (Female vs Male)      |                           0.043 |                      0.409 |                          0.043 |
| System B | Race (Non-White vs White) |                           0.029 |                      0.543 |                          0.026 |

## Table 4. Rates by group

| System   | Attribute   | Group     |   People |   Actual >50K rate |   Selection rate (predicted >50K) |   True-positive rate (recall) |
|:---------|:------------|:----------|---------:|-------------------:|----------------------------------:|------------------------------:|
| System A | Sex         | Female    |     4913 |              0.113 |                             0.065 |                         0.393 |
| System A | Sex         | Male      |    10147 |              0.310 |                             0.236 |                         0.521 |
| System A | Race        | Non-White |     2090 |              0.159 |                             0.121 |                         0.476 |
| System A | Race        | White     |    12970 |              0.260 |                             0.190 |                         0.504 |
| System B | Sex         | Female    |     4913 |              0.113 |                             0.030 |                         0.147 |
| System B | Sex         | Male      |    10147 |              0.310 |                             0.073 |                         0.190 |
| System B | Race        | Non-White |     2090 |              0.159 |                             0.034 |                         0.160 |
| System B | Race        | White     |    12970 |              0.260 |                             0.063 |                         0.186 |
