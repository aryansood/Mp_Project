# Project 3 - Human Motion Prediction
## Model description

The model was adapted from the paper ["A Spatio-temporal Transformer for 3D Human Motion Prediction"](https://ait.ethz.ch/motiontransformer) with two main changes:
- removed masks
- made it non auto-regressive, i.e. it produces 24 predictions at once instead of one at a time, for faster and more accurate inference and training 

The pytorch model structure is the following:
```python
TransformerTemporalPos(
  (pos_encoder): PositionalEncoding(
    (dropout): Dropout(p=0.1, inplace=False)
  )
  # here X goes from 1 to 8, i.e. there are 8 attention layers
  (attentionX): AttentionModel(
    (multi_temp_head): MultiheadTemporalAttention()
    (multi_spat_head): MultiheadSpatialAttention()
    (dropout_temp): Dropout(p=0.1, inplace=False)
    (dropout_spat): Dropout(p=0.1, inplace=False)
    (layer_norm_temp): LayerNorm((128,), eps=1e-05, elementwise_affine=True)
    (layer_norm_spat): LayerNorm((128,), eps=1e-05, elementwise_affine=True)
    (linear1): Linear(in_features=128, out_features=256, bias=True)
    (linear2): Linear(in_features=256, out_features=128, bias=True)
    (dropout_mlp): Dropout(p=0.1, inplace=False)
    (layer_norm_mlp): LayerNorm((128,), eps=1e-05, elementwise_affine=True)
  )
  (linear_final): Linear(in_features=128, out_features=9, bias=True)
)
```
