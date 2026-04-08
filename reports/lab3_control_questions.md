# Lab 3 Control Questions

## 1. What is a hyperparameter?

A hyperparameter is a training setting chosen before or during optimization that is not learned directly from data by gradient descent. Examples in this lab are:

- learning rate
- optimizer type
- activation function
- batch size

Weights of the neural network are learned during training, but hyperparameters are selected by the researcher or by a search algorithm such as GridSearch or Optuna.

## 2. How is GridSearch different from Optuna?

`GridSearch` checks every combination from a predefined search space. It is deterministic and easy to explain, but it can be slow when the number of combinations grows.

`Optuna` is a smarter hyperparameter optimization framework. It suggests new trials based on previous results and usually finds strong configurations faster than brute-force search, especially when the search space becomes larger.

## 3. Why is a validation set needed?

The validation set is used to compare hyperparameter configurations during search. It allows us to estimate which configuration generalizes better without touching the test set.

In this lab:

- `train` is used for fitting the model
- `validation` is used for hyperparameter selection
- `test` is used only once for final evaluation

## 4. Why must the test set not participate in hyperparameter tuning?

If the test set is used during tuning, then the selected hyperparameters indirectly adapt to that test data. In that case, the reported test accuracy becomes optimistic and no longer represents an honest final evaluation.

That is why the test set must remain untouched until the best configuration has already been chosen.

## 5. What exactly was optimized in this lab?

The optimized target was:

- `validation accuracy`

The searched hyperparameters were:

- `learning rate`
- `optimizer`
- `activation`
- `batch size`

The goal was to maximize validation accuracy while comparing the time and quality of two search algorithms.

## 6. Why can one method be faster or more accurate than the other?

`GridSearch` is guaranteed to evaluate all combinations, so it is exhaustive but may be slower.

`Optuna` can be faster because it does not need to treat all configurations equally. It can focus more on promising regions of the search space based on earlier trials.

However, if the search space is small and fully enumerable, `GridSearch` can still be a strong and very transparent baseline.

## 7. Why is it useful to retrain the best configuration after the search?

After hyperparameter tuning, the best configuration is retrained on `train + validation` to use more labeled data for the final model. Then this final model is evaluated once on the test set.

This gives a more realistic final model than simply keeping one temporary trial from the tuning stage.

## 8. Which metric was used for the final comparison?

Two families of metrics were compared:

- search-stage metric:
  - best validation accuracy
- final evaluation metric:
  - final test accuracy

In addition, total search runtime was compared to show the computational trade-off between `GridSearch` and `Optuna`.
