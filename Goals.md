# KCAP-2026--Gravitational-Lens-Detection
This repository contains resources for the KCAP 2026 project regarding analysis of gravitational lens and einstein ring images using vision transformers. The traditional way to analyse images of gravitational lensing phenomena is to fit models and find the best-fit model that matches the observed data then work from there. We want to see how well this compares in reliability and speed to training a vision transformer to do the same thing and looking at the results.

Tentatively, the goals of the projects are to probe some of the following questions:
1. Comparing the reliability of the neural network v/s traditional numerical optimisation. On simulated Hubble-like lenses, how does a neural network compare with traditional model fitting, in accuracy and in time per lens?
2. How well does the model work on real life images (particularly images from the SLACS survey) as compared to published measurements?
3. What is the best way to simulate data to train the model well (i.e., which things matter the most in terms of realistic blurring, noisiness, shapes, etc.) to face real-life data?
