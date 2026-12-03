# Adult dataset - cleaning summary

## Rows

| Split | Raw rows | Rows with a '?' | Clean rows | >50K rate |
|---|---|---|---|---|
| Train | 32,561 | 2,399 | 30,162 | 24.9% |
| Test | 16,281 | 1,221 | 15,060 | 24.6% |

## Missing values ('?') by column

|                |   train_missing |   test_missing |
|:---------------|----------------:|---------------:|
| workclass      |            1836 |            963 |
| occupation     |            1843 |            966 |
| native_country |             583 |            274 |

Duplicate rows in clean train set: 23

## >50K rate by sex (train + test, clean)

| sex    |   count |   gt_50k_rate |   share_of_data |
|:-------|--------:|--------------:|----------------:|
| Male   |   30527 |         0.312 |           0.675 |
| Female |   14695 |         0.114 |           0.325 |

## >50K rate by race (train + test, clean)

| race               |   count |   gt_50k_rate |   share_of_data |
|:-------------------|--------:|--------------:|----------------:|
| White              |   38903 |         0.262 |           0.860 |
| Black              |    4228 |         0.126 |           0.093 |
| Asian-Pac-Islander |    1303 |         0.283 |           0.029 |
| Amer-Indian-Eskimo |     435 |         0.122 |           0.010 |
| Other              |     353 |         0.127 |           0.008 |

## Proxy check: relationship x sex (train + test, clean)

| relationship   |   Female |   Male |
|:---------------|---------:|-------:|
| Husband        |        1 |  18665 |
| Not-in-family  |     5412 |   6290 |
| Other-relative |      610 |    739 |
| Own-child      |     2929 |   3697 |
| Unmarried      |     3653 |   1135 |
| Wife           |     2090 |      1 |

## Proxy check: marital_status x sex (train + test, clean)

| marital_status        |   Female |   Male |
|:----------------------|---------:|-------:|
| Divorced              |     3785 |   2512 |
| Married-AF-spouse     |       21 |     11 |
| Married-civ-spouse    |     2213 |  18842 |
| Married-spouse-absent |      274 |    278 |
| Never-married         |     6513 |   8085 |
| Separated             |      852 |    559 |
| Widowed               |     1037 |    240 |

## Sex balance within each race (row %)

| race               |   Female |   Male |
|:-------------------|---------:|-------:|
| Amer-Indian-Eskimo |    0.382 |  0.618 |
| Asian-Pac-Islander |    0.335 |  0.665 |
| Black              |    0.493 |  0.507 |
| Other              |    0.357 |  0.643 |
| White              |    0.305 |  0.695 |
