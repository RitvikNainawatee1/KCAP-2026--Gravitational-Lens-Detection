# Week 3: Traditional fitting, error bars and ViTs

Last week we trained a CNN that looks at a lens image and predicts 7 numbers, and this week we're going to see how far we can actually trust it. We'll check if it's any better than the traditional way of measuring a lens, whether it can tell us how sure it is, and whether a Vision Transformer does a better job on the same images.

## Code

The notebooks are in the `Code` folder and it's best to go through them in this order.

| Notebook | What it does | GPU? |
|---|---|---|
| `classical fitting.ipynb` | Measures lenses the traditional way and compares them with your CNN | No |
| `uncertainty.ipynb` | Makes the CNN give error bars and checks if they're honest | Yes |
| `vit training.ipynb` | Trains a small ViT and compares it with your CNN | Yes |

## Before you start

You'll need a few things from Week 2 in the folder you run the notebooks from. That's the `train.npz`, `val.npz` and `test.npz` files in a `data` folder, and your `cnn.pt`. Use the CNN you trained for 30 epochs, because with a 1 epoch one none of the comparisons really mean anything.

You also need the harder test set. If you didn't make it for the assignment, run this in the Week 2 dataset notebook

    make_dataset(2000, "data/test_hard.npz", seed=4, lens_light=True, psf_moffat=True)

and install two more packages on top of what you had last week

    pip install emcee corner

All the training cells are set to 1 epoch so you can check everything runs first, and then you change it to 30 for the real thing.

The fitting and the ensemble both take a long time so start them early and leave them running. They save as they go, so if something stops you can just run the cell again and it carries on. If you're on Colab, keep the saved files on Google Drive or download them, because Colab deletes everything once the session ends.

## Notes

### Traditional fitting

The idea is that you guess the lens parameters, draw what the image would look like with those numbers, and compare it with the real image pixel by pixel. Then you change the guess and keep going until the two match. How well they match is measured by the likelihood, which goes up as the match gets better.

We do it in two steps. First PSO finds the best match, which works by moving a whole group of guesses around together, with each one pulled towards the best spot it has found and the best spot the group has found. Then MCMC wanders around near that best match, and how far it spreads out gives us the error bars.

The main problem is that PSO can get stuck on an answer that looks better than everything near it but is still wrong. In my test run, one lens with a true Einstein radius of 0.72 came out as 0.91 when PSO started from 1.2, but starting from 0.8 or 1.7 gave the right answer. So we run it from three starting points and keep the one with the highest likelihood, and the nice thing is you don't need to know the true answer to pick it.

Some parameters are also hard to tell apart. Ellipticity and shear both stretch the image, so changing one can partly cancel out the other, and you'll see this as a tilted blob in the corner plot.

### Error bars from a network

A network can be unsure for two different reasons. Sometimes the image just isn't clear enough because it's faint or noisy or the arc is cut off at the edge, and more training data won't fix that. Other times the network hasn't seen anything like the image before, and that's something better training data can fix. The first kind is called aleatoric uncertainty and the second is epistemic, but the names matter less than the idea.

For the first kind we make the network predict an error bar along with every value, and we train it with a loss that punishes it for being too confident and also for being too vague. For the second kind we train a few copies of the same network from different random starting points and look at how much they disagree. That's called a deep ensemble.

Then we check if the error bars are honest. If the network says 1.20 +/- 0.05 then the true value should be inside that range about 68% of the time, and if it's only inside 40% of the time the network is overconfident. When the error bars match what actually happens we say it's calibrated.

Two things are easy to get wrong here. A network can be calibrated and still be useless, for example if it always gives huge error bars. And being calibrated on our simulations doesn't mean it will be on real images, which is why we test it on the harder set as well. When I tried a smaller version of this, the true Einstein radius was inside the error bar 76% of the time on the normal test set but only 5% of the time on the harder one, and the error bars barely got any bigger. So keep an eye out for that.

### Vision Transformers

A CNN looks at small areas first and slowly builds up to the whole image, but a ViT cuts the image into patches and lets every patch look at every other patch from the very first layer. That could help with lenses, since the arcs on opposite sides of a ring come from the same source galaxy.

The catch is that a ViT doesn't know that nearby pixels belong together and has to learn it from the data, so it usually needs more training images than a CNN. The last part of the notebook tests this by training both on different amounts of data.

When you compare the two, keep everything else the same, so the same data, the same number of epochs and the same loss. Otherwise you can't really tell what caused the difference.

## Reading

Same as last week, the main papers are the ones I'd really like you to read and the rest are there if you need them.

### Main papers

**1. Pearson et al. (2021), Strong lens modelling: comparing and combining Bayesian neural networks and parametric profile fitting**
https://arxiv.org/pdf/2103.03257
This is the closest paper to what we're doing this week. They compare a CNN with traditional fitting and also try using the CNN's answer as the starting guess for the fit. Look at how they made the comparison fair.

**2. Perreault Levasseur, Hezaveh and Wechsler (2017), Uncertainties in parameters estimated with neural networks: application to strong gravitational lensing**
https://arxiv.org/pdf/1708.08843
The follow up to last week's Hezaveh paper, and it's about getting error bars for the same problem. It's pretty short, so focus on how they check that the error bars are right.

**3. Lakshminarayanan, Pritzel and Blundell (2017), Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles**
https://arxiv.org/pdf/1612.01474
Where our ensemble idea comes from. Section 2 is the important bit.

**4. Huang et al. (2022), Strong Gravitational Lensing Parameter Estimation with Vision Transformer**
https://arxiv.org/pdf/2210.04143
They use a ViT on lens images and compare it with a ResNet, so it's a good one to read alongside the third notebook. Their images are lensed quasars and not galaxies, so they look a bit different from ours.

### Supporting papers and resources

**Fitting and MCMC**

- Hogg, Bovy and Lang (2010), Fitting a model to data: https://arxiv.org/pdf/1008.4686
  Explains likelihoods using a straight line fit, and the first few sections are enough.
- Hogg and Foreman-Mackey (2017), Using Markov Chain Monte Carlo: https://arxiv.org/pdf/1710.06068
  Practical advice on MCMC, like how to tell if you've run it long enough.
- emcee documentation: https://emcee.readthedocs.io
  The MCMC package lenstronomy uses. The first tutorial is a good place to start.
- lenstronomy documentation: https://lenstronomy.readthedocs.io
  Check here if you want to know what a setting in the fitting notebook does.

**Uncertainty**

- Kendall and Gal (2017), What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?: https://arxiv.org/pdf/1703.04977
  Probably the clearest explanation of the two kinds of uncertainty.
- Guo et al. (2017), On Calibration of Modern Neural Networks: https://arxiv.org/pdf/1706.04599
  About networks being overconfident. It's written for classification but the idea is the same.
- Gal and Ghahramani (2016), Dropout as a Bayesian Approximation: https://arxiv.org/pdf/1506.02142
  Another way to get error bars that only needs one network. Optional.

**Transformers**

- The Illustrated Transformer and the ViT paper from the Week 2 list are worth going back to if the ViT notebook doesn't make sense.
- Touvron et al. (2021), Training data-efficient image transformers: https://arxiv.org/pdf/2012.12877
  How to train a ViT when you don't have a huge dataset. Optional.

## By the end of the week you should have

- fits for around 10 test lenses compared with your CNN
- a coverage plot for the normal test set and one for the harder test set
- a table comparing the CNN and the ViT on all 7 parameters

If you get stuck on something, post it in the group with the error and what you've already tried.
