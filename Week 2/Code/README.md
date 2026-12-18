# Week 2 code

There are two notebooks here. Go through them in order.

**dataset creation.ipynb**

Makes the simulated lens images we train on. It starts by drawing a single lens so you can see how it works, then a bunch of random ones, and at the end it makes the full train, val and test datasets and saves them in a `data` folder.

The full dataset takes a while to make (around 10 to 25 minutes for 50k images), so start it early. If it's too slow, 20k training images is fine for now.

**cnn training.ipynb**

Trains a small ResNet to predict the 7 lens parameters from the images. Then it plots predicted vs true values and shows which images the network gets wrong.

Run this one on a GPU. On Colab, go to Runtime, then Change runtime type, and pick a GPU. It'll be really slow on a laptop CPU. You'll need to upload the `train.npz`, `val.npz` and `test.npz` files from the first notebook, or put them on Google Drive.

Start with `EPOCHS = 1` to check everything works, then change it to 30.

**A couple of things**
- Don't push the `data` folder or `cnn.pt` to GitHub, they're too big.
- If you get an error, post it in the group with what you've already tried.
