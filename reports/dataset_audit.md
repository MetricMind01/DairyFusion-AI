# Dataset audit

## Split summary

| Split | Images | Objects | Polygon rows converted | Box rows retained | Invalid rows |
|---|---:|---:|---:|---:|---:|
| Train | 393 | 864 | 446 | 418 | 0 |
| Val | 69 | 155 | 88 | 67 | 0 |
| Test | 27 | 54 | 32 | 22 | 0 |

## Object counts by class

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| cup | 393 | 69 | 27 | 489 |
| dustparticle | 50 | 4 | 4 | 58 |
| eyelash | 30 | 4 | 2 | 36 |
| foam | 49 | 16 | 2 | 67 |
| hair | 39 | 5 | 5 | 49 |
| insect | 52 | 12 | 3 | 67 |
| overfill | 10 | 9 | 1 | 20 |
| plasticparticle | 76 | 8 | 4 | 88 |
| residue | 64 | 16 | 0 | 80 |
| underfill | 16 | 5 | 0 | 21 |
| waterbubble | 58 | 2 | 2 | 62 |
| waterlayer | 27 | 5 | 4 | 36 |

## Findings and caveats

- The source archive contains 489 images: 393 train, 69 validation, and 27 test.
- The normalized dataset has 1,073 object annotations: 566 polygon rows converted to axis-aligned boxes and 507 existing box rows retained.
- No invalid annotation rows were found during conversion.
- The `cup` class appears once per image and represents the package/reference object, not a defect. It should not be counted as a defect class when discussing quality outcomes.
- The held-out test split has no `residue` or `underfill` objects. Recall for those two classes cannot be measured from this test split.
- The test set has only 27 images. Treat test metrics as a small-sample estimate, not a robust production performance guarantee.
- Class counts are imbalanced. Review per-class precision/recall and the confusion matrix; aggregate mAP can hide weak rare-class performance.
- The source labels combine polygons and boxes. Converting polygons to boxes preserves object presence but discards contour shape; train a segmentation model instead if masks are required.

No trained weights or model accuracy are included in this audit.
