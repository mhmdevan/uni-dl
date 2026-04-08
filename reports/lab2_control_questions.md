# Lab 2 Control Questions

## 1. What is special about the ResNet architecture?

The key feature of ResNet is residual connections, also called skip connections. They pass the input of a block directly forward through the network and help combat degradation of quality as network depth increases. This makes deep models easier to train.

## 2. What color model standards do you know besides RGB?

Besides RGB, commonly used color models include:

- grayscale
- CMYK
- HSV
- HSL
- LAB
- YCbCr

## 3. Why do we use the transform function?

`transform` is used to bring images into a format suitable for the neural network:

- resize the image;
- crop to a fixed size;
- convert the image to a tensor;
- adjust the number of channels to the required format;
- normalize pixel values.

## 4. Which Python library reads images and what data type does it store them as?

The lab example uses `skimage.io.imread`, and images are stored as `numpy.ndarray`. As a fallback, `PIL.Image` can be used and then converted to `numpy.ndarray` or a tensor.

## 5. Is it required to split data into training and test sets in this lab?

Yes, it is required. This is explicitly stated in the assignment. Without a train/test split it is impossible to correctly evaluate model quality on data the model has not seen during training.

## 6. Does DataLoader shuffle data?

`DataLoader` shuffles data only if `shuffle=True` is explicitly passed. Typically:

- `shuffle=True` is used for the train loader;
- `shuffle=False` is used for the test loader.

## Supplement

The questions from Lab 1 are also relevant here. Answers to them are prepared in the file:

`reports/lab1_control_questions.md`
