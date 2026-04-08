# Lab 1 Control Questions

## 1. How many input and output layers does the neural network have for this task in general?

The number of inputs depends on how text is represented. In this lab, words are first converted to token ids, then passed through `EmbeddingBag`, so the number of input features does not equal the number of characters or words in a sentence. The number of output neurons equals the number of classes: `4` (`IT`, `business`, `crime`, `sport`).

## 2. What is learning rate?

`Learning rate` is the step size used by the optimizer to update model weights after computing gradients. If the step is too large, training can become unstable. If it is too small, training will be slow.

## 3. What is a neural network layer called where every neuron receives values from all neurons of the previous layer?

Such a layer is called a fully connected layer: `fully connected`, `dense`, or `linear layer`.

## 4. Can a neural network have a single output neuron in classification tasks?

Yes, it can, but typically only for binary classification. For multi-class classification it is more common to use a number of output neurons equal to the number of classes. In this lab there are `4` classes, so the output layer has `4` neurons.

## 5. What is a metric?

A metric is a numerical measure of model quality. In this lab the primary metric is `accuracy`, which is the fraction of news articles classified correctly.

## 6. What is the difference between accuracy and log loss?

`Accuracy` shows the fraction of correct predictions. `Log loss` measures the quality of the probabilities produced by the model and penalizes confident wrong answers more heavily. As a result, two models with the same accuracy can have different log loss values.

## 7. In what format are words fed into your neural network?

Words are not passed as strings. The text is split into words by a `tokenizer`, then each word is converted to a numeric id through a `vocab`. The token ids are then passed to the `EmbeddingBag` layer, which maps them to embedding vectors.

## 8. Which weight optimization algorithm did you use when training the neural network?

The baseline implementation uses `AdamW`. This is a variant of Adam with more correct handling of weight decay. It is a good starting optimizer for this kind of text classification task.

## 9. Give examples of other tasks, besides classification, for which neural networks are used.

Neural networks are used for regression, machine translation, text generation, speech recognition, image segmentation, object detection, recommendation systems, anomaly detection, and time series forecasting.
