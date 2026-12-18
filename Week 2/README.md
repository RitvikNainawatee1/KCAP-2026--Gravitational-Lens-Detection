# Week 2: Datasets and CNNs

This week we're making a big simulated dataset of Hubble-like lens images and training our first neural network to predict the lens parameters from them.

## Code

- `code/make_dataset.py` makes the simulated lens images
- `code/train_cnn.py` is the reference CNN
- `code/hst_sie.yaml` is only needed if you want to use deeplenstronomy, you can ignore it otherwise

## Getting started

First set up your environment using the README in the `environment` folder (use `requirements_main.txt`).

Then try making a small dataset just to check everything works:

    python code/make_dataset.py --n 50 --out data/smoke.npz --seed 1

If that works, make the actual datasets. The training one takes a while so leave it running:

    python code/make_dataset.py --n 50000 --out data/train.npz --seed 1
    python code/make_dataset.py --n 5000 --out data/val.npz --seed 2
    python code/make_dataset.py --n 5000 --out data/test.npz --seed 3

To train the reference CNN, run it for 1 epoch first to check it works, and then do the full run:

    python code/train_cnn.py --train data/train.npz --val data/val.npz --loss mse --epochs 30

Colab , Kaggle or your laptop's d-GPUs are fine for this, it'll be really slow on a laptop CPU.

Don't push the `.npz` datasets or `.pt` model files, they're too big for GitHub.

## Reading

The main papers are the ones I really want you to read this week. Everything under supporting papers is there to help you understand them, so pick and explore whatever you need.

### Main papers

**1. Hezaveh, Perreault Levasseur and Marshall (2017), Fast automated analysis of strong gravitational lenses with convolutional neural networks**
https://arxiv.org/pdf/1708.08842
The paper our whole project is built on, so read all of it, it's pretty short. Note down how they made their training images, what the network predicts and how they checked if it was accurate.

**2. He et al. (2016), Deep Residual Learning for Image Recognition (ResNet)**
https://arxiv.org/pdf/1512.03385
The network we're using is a small ResNet. Sections 1 to 3 are enough. The main thing to get is the skip connection and why it helps.

**3. Vaswani et al. (2017), Attention Is All You Need**
https://arxiv.org/pdf/1706.03762
The original transformer paper. It's quite dense so read the Illustrated Transformer first (it's in the supporting list below).

**4. Dosovitskiy et al. (2021), An Image is Worth 16x16 Words (ViT)**
https://arxiv.org/pdf/2010.11929
How transformers are used on images by cutting them into patches.

Papers 1 and 2 are directly related to the project. Papers 3 and 4 are good to read to understand transformers better.

### Supporting papers and resources

**Deep learning basics**

- 3Blue1Brown, Neural Networks videos: https://www.3blue1brown.com/topics/neural-networks
  Watch the first 3 or 4, it'll be enough to get a basic idea of how neural networks work.
- PyTorch 60-minute blitz: https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html
  Do this, it'll really help you write the network yourself.
- Dive into Deep Learning: https://d2l.ai/pdf/Dive-into-Deep-Learning-pytorch.pdf
  Read Chapter 6, sections 6.1 to 6.5 (pages 341 to 381). You can skip LeNet and the exercises.

**CNNs**

- Stanford CS231N notes on CNNs: https://cs231n.github.io/convolutional-networks/
  Really clear explanation of convolutions, pooling and receptive fields. Probably the most useful thing here if you're new to CNNs.
- Ioffe and Szegedy (2015), Batch Normalization: https://arxiv.org/pdf/1502.03167
  Our network uses BatchNorm, so useful to know what it does.
- Kingma and Ba (2014), Adam: https://arxiv.org/pdf/1412.6980
  We train with a version of Adam. Just read the algorithm box on page 2.
- Karpathy, A Recipe for Training Neural Networks: http://karpathy.github.io/2019/04/25/recipe/
  How to debug training. Read it once your network is running and doing something weird.

**Transformers**

- The Illustrated Transformer (Jay Alammar): https://jalammar.github.io/illustrated-transformer/
  It explains attention with pictures and makes the original paper a lot easier. It's written for language, so think of each word as a small patch of an image. If possible, read this before paper 3.
- The Annotated Transformer: https://nlp.seas.harvard.edu/annotated-transformer/
  Paper 3 with PyTorch code written next to each part, if you understand things better from code.

**Lensing and ML**

- Pearson, Li and Dye (2019), CNNs for modelling large strong galaxy-lens samples: https://arxiv.org/pdf/1904.06199
  How the lens galaxy's light and the noise level affect CNN accuracy.
- Morgan et al. (2021), deeplenstronomy: https://arxiv.org/pdf/2102.02830
  Only if you want to make the dataset with deeplenstronomy instead of our script.

## How to read a paper

Since most of y'all might be new to reading research papers, here's a quick guide.

You don't read a research paper start to finish like a textbook, nobody does. Read it in a few passes and skip a lot on the first go.

**First pass.** Read the title, abstract and conclusion, and look at all the figures and their captions. The figures usually tell you most of the story. After this you should be able to say in two sentences what problem they solved and what they found.

**Second pass.** Read the introduction and the methods properly. If a paragraph still doesn't make sense after two reads, mark it and keep going. Then go back to the figures and actually understand them, like what's on each axis and what the plot is showing.

**Third pass.** Go back to one specific part you need, like how they made their training data or what their network looked like, and read just that carefully. You'll mostly do this later in the project.

**Going further.** Once you're done, go back to the parts you marked or didn't understand and read up on them separately. A blog post, a lecture video or one of the supporting resources usually explains a topic more simply than the paper does. And if something in the paper seemed interesting, feel free to go deeper into it, even if it's not directly needed for the project.

**What to skip.** You don't need to read every part of a paper. You can usually skip the citations, so don't go and read every paper they mention unless you really need it. You can also skip the related work section, since it's mostly a list of other papers. For long maths derivations, just read the sentence before and after the equation to see what it's for. And the appendix is only worth opening if you need a specific detail, like the exact settings they used.

**A few tips.** Keep a short list of words that keep coming up and look up only those. It's fine to paste a confusing paragraph into ChatGPT or Claude, but don't just ask it to summarise the whole paper, because those summaries often miss things or get numbers wrong. And if you're still lost, skip to the figures and conclusion and bring your questions to the session. Being confused by a paper is completely normal. Papers are written for people already working in that area, so even experienced researchers usually don't understand every part on the first read.

## Assignment

The assignment is in the `assignment` folder (coming soon).

If you get stuck on anything, post in the group with the error and what you've already tried.
