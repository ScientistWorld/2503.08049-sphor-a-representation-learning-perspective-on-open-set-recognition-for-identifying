# Paper's Method

## Key Contribution

SpHOR is a two-stage open-set recognition training procedure that explicitly structures the representation space before fitting the final classifier.

## Approach

Stage one trains an encoder and projection head on known-class data. Projected features are L2-normalized and aligned to learnable normalized class label embeddings with a soft-label von Mises-Fisher alignment loss. The method applies label smoothing and Mixup before this representation loss, so mixed or ambiguous samples are trained against soft class memberships. A separate orthogonality regularizer pushes the label embeddings toward distinct directions.

Stage two discards the projection head and label embeddings, freezes the encoder, and trains a classifier on the encoder's unnormalized features with cross-entropy. At test time, open-set detection uses a scoring rule such as MaxLogit over classifier logits, while closed-set labels come from the classifier.

## Main Claims

- Primary: explicitly shaped spherical representations improve open-set detection while preserving known-class accuracy.
- Secondary: Mixup and label smoothing improve complementary feature-separation properties, and the orthogonality regularizer improves class-direction dispersion.
- Secondary: the representation loss scales linearly in batch size times class count, avoiding pairwise contrastive training costs.
