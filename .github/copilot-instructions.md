# Copilot Instructions for `single_tan_nilm`

## Build, test, and lint commands

This repository does not define a project-level build, lint, or test runner (no `pyproject.toml`, `requirements*.txt`, `pytest`/`unittest` test suite, or `Makefile` found).

Use this smoke check for a forward pass through the model:

```bash
python -m nnet.tans
```

Single-test command: not available (no test framework or test files are present).

## High-level architecture

The repository is a compact PyTorch model package under `nnet/`:

- `nnet/tans.py` defines `TAN_Plus`, the end-to-end model and loss helpers.
- `nnet/cnns.py` defines reusable convolutional/TCN/speaker-conditioning blocks.
- `nnet/norm.py` defines channel-wise and global normalization layers used across blocks.

`TAN_Plus` data flow (main separation path):

1. Mixture waveform `x` (`[N, T]`) is encoded by `encoder_1d_short` into latent features.
2. Features are normalized (`ChannelwiseLayerNorm`) and projected (`Conv1D` 1x1).
3. Four speaker-conditioned TCN stages run (`conv_block_1..4` + each `_other` residual stack).
4. Temporal modeling is applied with `TransformerEncoderLayer` (self-attention + BiLSTM feedforward block).
5. A mask head predicts latent mask (`mask1`) and applies it to encoder features.
6. `decoder_1d_short` reconstructs waveform output; model also returns speaker classification logits via `pred_linear`.

Auxiliary speaker path:

1. Auxiliary waveform `aux` is encoded with the same short encoder.
2. `spk_encoder` (norm + conv + `ResBlock`s + final conv) extracts speaker features.
3. Time average pooling uses `aux_len`-derived frame count to produce one embedding vector.
4. That embedding conditions speaker-aware TCN blocks and is also used for classification.

## Key conventions in this codebase

- Internal temporal tensors are channel-first (`[batch, channels, frames]`); raw waveform inputs are `[batch, samples]`.
- `Conv1D`/`ConvTrans1D` wrappers accept both 2D and 3D inputs and normalize shapes internally.
- Causal TCN mode explicitly crops right padding (`y[:, :, :-self.dconv_pad]`) after depthwise conv.
- Speaker-conditioning variants are encoded by block class choice:
  - `TCNBlock_Spk1`: multiplicative fusion (`x * aux`)
  - `TCNBlock_Spk2`: additive fusion (`x + aux`)
  - `TCNBlock_Spk`: concatenation fusion (`cat([x, aux], dim=1)`)
  - `TCNBlock_Spk_no_aux`: no speaker fusion
- `TAN_Plus` currently uses `TCNBlock_Spk1` in all four speaker-conditioned stages.
- Loss helpers in `tans.py` return a pair `(reconstruction_loss, ce_loss)` and expect model output as `(separated_waveform, speaker_logits)`.
- Imports are package-relative (`from .cnns ...`, `from .norm ...`), so module execution should be done from repo root (`python -m nnet.tans`).
