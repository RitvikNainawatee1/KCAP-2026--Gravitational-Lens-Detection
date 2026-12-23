# Week 2 Assignment: Datasets and CNNs

**Deadline:** 30 December 2026

## Part 1: Dataset Generation

Use `dataset creation.ipynb` to generate the training, validation and test sets. The recommended sizes are 50,000, 5,000 and 5,000 images respectively. A training set of 20,000 images is acceptable if computation time is a constraint.

Report the following:
1. The number of images and the random seed used for each set.
2. Two features of real Hubble images that the baseline simulations do not include.

## Part 2: Network Implementation

Implement a convolutional neural network in PyTorch that predicts the Einstein radius (`theta_E`) from a lens image. Train it on the dataset from Part 1. The architecture should be your own and not a copy of the reference network.

Submit the following:
1. The notebook containing the implementation.
2. A plot of predicted against true `theta_E` on the test set.
3. The RMS error on the test set.
4. A brief description of the architecture and any difficulties encountered.

## Part 3: Reference CNN

Train the network in `cnn training.ipynb` for 30 epochs.

Submit the following:
1. The training and validation loss curves.
2. Plots of predicted against true values for all seven parameters.
3. A table of the RMS error for each parameter.

Answer the following:
1. Which parameters are predicted most and least accurately? Suggest a reason for the difference.
2. How does the reference network compare with your network from Part 2 in predicting `theta_E`? Identify the factors most likely responsible.

## Part 4: Error Analysis

Using the reference CNN, examine how the error in `theta_E` depends on:
1. Source brightness
2. The true value of `theta_E`
3. The offset between the source and the lens centre

Include the corresponding plots and the 12 test images with the largest errors. In approximately half a page, describe which types of images are most difficult for the network. Discuss whether these errors arise from limitations of the network or from insufficient information in the images.

## Part 5: Experiment

Complete **one** of the following. State the expected outcome, the observed result and a possible explanation.

**Option A: Training set size.** Train the reference CNN on 5,000 images, 10,000 images and the full training set, keeping all other settings fixed. Plot the RMS error in `theta_E` against the number of training images.

**Option B: Performance on realistic images.** Generate a test set of 2,000 images with lens light and a Moffat PSF enabled:

```python
make_dataset(2000, "data/test_hard.npz", seed=4, lens_light=True, psf_moffat=True)
```

Evaluate the trained reference CNN on this set without retraining, and compare the RMS errors with those from the original test set.

**Option C: Data augmentation.** Add random horizontal flips to the training procedure, with the signs of `e2`, `gamma2` and `center_x` reversed for each flipped image. Verify that applying the flip twice recovers the original image and labels. Compare the RMS errors with and without augmentation.

## Submission

Submit the following:
1. All notebooks, with outputs visible.
2. A report in `README.md` containing the required plots, tables and answers.

Dataset files (`.npz`) and model files (`.pt`) should not be included.
