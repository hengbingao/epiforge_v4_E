# -*- coding: utf-8 -*-
"""EpiForge V4 -- predicting the epigenomic effect of dCas9-SunTag recruitment.

Submodules are layered by dependency; upper layers may import lower ones, not the reverse:

    intervals / raster / peakfiles / annot    low-level interval and signal ops, pure numpy
    tokens                                     building the token tables
    dataset_v4 / strata                        anchor-neighbourhood dataset
    model_v4                                   the model (requires torch)
    metrics                                    metrics and the noise ceiling
    figures/                                   plotting, one module per figure

Table building and the baselines do not need torch -- only model_v4 imports it.
"""
__version__ = "4.1.0"
