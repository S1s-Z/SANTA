# SANTA

Hi, this is the code of our paper "SANTA: Separate Strategies for Inaccurate and Incomplete Annotation Noise in Distantly-Supervised Named Entity Recognition" accepted by ACL 2023 Findings. Our paper is available [here](https://arxiv.org/pdf/2305.04076.pdf).

## News:

Accepted by ACL 2023 Findings. 2023.05

Code released at Github. 2023.08

## Preparation
Download different pretrained LMs into resource/ 

Use environments.yaml to get the right environments

## Reproduce results
For Conll03:

>sh train_conll03.sh

For EC:

>sh train_EC.sh

For Webpage:

>sh train_NEWS.sh

For OntoNotes5.0:

>sh train_onto.sh

For BC5CDR:

>sh train_bc5cdr.sh

We got our results in single A40.


Clarification: We no longer recall with certainty whether the original evaluation script used micro- or macro-averaging to compute F1. It is also possible that we first computed macro-averaged precision and recall separately and then took their harmonic mean to obtain F1. We are currently looking into this. As the paper was published in 2023, recovering and verifying the original evaluation script may take some time. We will update this README as soon as we have further information.

Our preliminary analysis suggests that the F1 scores in Table 4 may have been computed as the harmonic mean of macro-averaged precision and recall. This possibility is consistent with the reported results given the entity distribution in the Webpage test set (LOC: 22, PER: 59, ORG: 67, MISC: 0). However, the original evaluation protocol remains to be verified.
