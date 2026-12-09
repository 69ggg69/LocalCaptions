"""Standalone GigaAM SSL and dual-head ASR, adapted from the MIT-licensed
native package.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import re
import shutil
import unicodedata
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from subprocess import CalledProcessError, run
from typing import (
    Any,
    Dict,
    Iterator,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
    cast,
)

import numpy as np
import omegaconf
import soundfile as sf
import torch
import torchaudio
from sentencepiece import SentencePieceProcessor
from torch import Tensor, nn
from torch.jit import TracerWarning
from torch.nn import functional as F
from tqdm.auto import tqdm
from transformers import PretrainedConfig, PreTrainedModel
from transformers.utils import cached_file


@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class TranscriptionResult:
    text: str
    words: Optional[List[Word]] = None

    def __str__(self) -> str:
        return self.text


SAMPLE_RATE = 16000


def load_audio(audio_path: str, sample_rate: int = SAMPLE_RATE) -> Tensor:
    """
    Load an audio file and resample it to the specified sample rate.
    """
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-threads",
        "0",
        "-i",
        audio_path,
        "-f",
        "f32le",
        "-ac",
        "1",
        "-acodec",
        "pcm_f32le",
        "-ar",
        str(sample_rate),
        "-",
    ]
    try:
        audio = run(cmd, capture_output=True, check=True).stdout
    except CalledProcessError as exc:
        raise RuntimeError("Failed to load audio") from exc
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        return torch.frombuffer(audio, dtype=torch.float32)


class SpecScaler(nn.Module):
    """
    Module that applies logarithmic scaling to spectrogram values.
    This module clamps the input values within a certain range and then applies
    a natural logarithm.
    """

    def forward(self, x: Tensor) -> Tensor:
        return torch.log(x.clamp_(1e-09, 1000000000.0))


class FeatureExtractor(nn.Module):
    """
    Module for extracting Log-mel spectrogram features from raw audio signals.
    This module uses Torchaudio's MelSpectrogram transform to extract features
    and applies logarithmic scaling.
    """

    def __init__(self, sample_rate: int, features: int, **kwargs):
        super().__init__()
        self.hop_length = kwargs.get("hop_length", sample_rate // 100)
        self.win_length = kwargs.get("win_length", sample_rate // 40)
        self.n_fft = kwargs.get("n_fft", sample_rate // 40)
        self.center = kwargs.get("center", True)
        self.featurizer = nn.Sequential(
            torchaudio.transforms.MelSpectrogram(
                sample_rate=sample_rate,
                n_mels=features,
                win_length=self.win_length,
                hop_length=self.hop_length,
                n_fft=self.n_fft,
                center=self.center,
                mel_scale=kwargs.get("mel_scale", "htk"),
                norm=kwargs.get("mel_norm", None),
                f_min=kwargs.get("lowfreq", 0),
                f_max=kwargs.get("highfreq", None),
            ),
            SpecScaler(),
        )

    def out_len(self, input_lengths: Tensor) -> Tensor:
        """
        Calculates the output length after the feature extraction process.
        """
        if self.center:
            return (
                input_lengths.div(self.hop_length, rounding_mode="floor").add(1).long()
            )
        else:
            return (
                (input_lengths - self.win_length)
                .div(self.hop_length, rounding_mode="floor")
                .add(1)
                .long()
            )

    def forward(self, input_signal: Tensor, length: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Extract Log-mel spectrogram features from the input audio signal.
        """
        return (self.featurizer(input_signal), self.out_len(length))


class CTCHead(nn.Module):
    """
    CTC Head module for Connectionist Temporal Classification.
    """

    def __init__(self, feat_in: int, num_classes: int):
        super().__init__()
        self.decoder_layers = torch.nn.Sequential(
            torch.nn.Conv1d(feat_in, num_classes, kernel_size=1)
        )

    def forward(self, encoder_output: Tensor) -> Tensor:
        return torch.nn.functional.log_softmax(
            self.decoder_layers(encoder_output).transpose(1, 2), dim=-1
        )

    def input_example(self):
        conv = self.decoder_layers[0]
        return (conv.weight.new_zeros(2, conv.in_channels, 24),)

    def input_names(self):
        return ["encoded"]

    def output_names(self):
        return ["log_probs"]

    def dynamic_axes(self):
        return {
            "encoded": {0: "batch", 2: "frames"},
            "log_probs": {0: "batch", 1: "frames"},
        }


class DualASRExport(nn.Module):
    output_names = ["encoded_len", "head_outputs"]

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.ctc = all((isinstance(head, CTCHead) for head in model.heads.values()))

    def forward(self, features, lengths, *language):
        encoded, lengths = self.model.forward_for_export(features, lengths, *language)
        encoded = encoded.transpose(1, 2)
        heads = self.model.heads.values()
        if self.ctc:
            outputs = _ctc_export_labels(encoded, heads)
        else:
            outputs = [head.joint.enc(encoded) for head in heads]
        return (lengths, torch.stack(outputs))

    def dynamic_axes(self):
        axes = self.model.encoder.dynamic_axes()
        del axes["encoded"]
        axes["head_outputs"] = {1: "batch", 2: "frames"}
        return axes


def _ctc_export_labels(encoded, heads):
    return [
        nn.functional.linear(encoded, conv.weight[..., 0], conv.bias).argmax(-1)
        for conv in (head.decoder_layers[0] for head in heads)
    ]


class RNNTJoint(nn.Module):
    """
    RNN-Transducer Joint Network Module.
    This module combines the outputs of the encoder and the prediction network using
    a linear transformation followed by ReLU activation and another linear projection.
    """

    supports_frame_windows = True

    def __init__(
        self, enc_hidden: int, pred_hidden: int, joint_hidden: int, num_classes: int
    ):
        super().__init__()
        self.enc_hidden = enc_hidden
        self.pred_hidden = pred_hidden
        self.pred = nn.Linear(pred_hidden, joint_hidden)
        self.enc = nn.Linear(enc_hidden, joint_hidden)
        self.joint_net = nn.Sequential(nn.ReLU(), nn.Linear(joint_hidden, num_classes))

    def joint(self, encoder_out: Tensor, decoder_out: Tensor) -> Tensor:
        """
        Combine the encoder and prediction network outputs into a joint representation.
        """
        enc = self.enc(encoder_out).unsqueeze(2)
        pred = self.pred(decoder_out).unsqueeze(1)
        return self.joint_net(enc + pred).log_softmax(-1)

    def input_example(self, batch_size: int = 8) -> Tuple[Tensor, Tensor]:
        device = next(self.parameters()).device
        enc = torch.zeros(batch_size, self.enc_hidden, 1)
        dec = torch.zeros(batch_size, self.pred_hidden, 1)
        return (enc.float().to(device), dec.float().to(device))

    def input_names(self) -> List[str]:
        return ["enc", "dec"]

    def output_names(self) -> List[str]:
        return ["joint"]

    def dynamic_axes(self) -> Dict[str, Dict[int, str]]:
        return {
            "enc": {0: "batch_size"},
            "dec": {0: "batch_size"},
            "joint": {0: "batch_size"},
        }

    def forward(self, enc: Tensor, dec: Tensor) -> Tensor:
        return self.joint(enc.transpose(1, 2), dec.transpose(1, 2))


class RNNTDecoder(nn.Module):
    """
    RNN-Transducer Decoder Module.
    This module handles the prediction network part of the RNN-Transducer architecture.
    """

    def __init__(self, pred_hidden: int, pred_rnn_layers: int, num_classes: int):
        super().__init__()
        self.blank_id = num_classes - 1
        self.pred_hidden = pred_hidden
        self.embed = nn.Embedding(num_classes, pred_hidden, padding_idx=self.blank_id)
        self.lstm = nn.LSTM(pred_hidden, pred_hidden, pred_rnn_layers)

    def predict(
        self, x: Optional[Tensor], state: Optional[Tensor], batch_size: int = 1
    ) -> Tuple[Tensor, Tensor]:
        """
        Make predictions based on the current input and previous states.
        If no input is provided, use zeros as the initial input.
        """
        if x is not None:
            emb: Tensor = self.embed(x)
        else:
            emb = torch.zeros(
                (batch_size, 1, self.pred_hidden), device=next(self.parameters()).device
            )
        g, hid = self.lstm(emb.transpose(0, 1), state)
        return (g.transpose(0, 1), hid)

    def input_example(self, batch_size: int = 8) -> Tuple[Tensor, Tensor, Tensor]:
        device = next(self.parameters()).device
        label = torch.zeros(batch_size, 1, dtype=torch.long).to(device)
        hidden_h = torch.zeros(self.lstm.num_layers, batch_size, self.pred_hidden).to(
            device
        )
        hidden_c = torch.zeros(self.lstm.num_layers, batch_size, self.pred_hidden).to(
            device
        )
        return (label, hidden_h, hidden_c)

    def input_names(self) -> List[str]:
        return ["x", "hi", "ci"]

    def output_names(self) -> List[str]:
        return ["dec", "ho", "co"]

    def dynamic_axes(self) -> Dict[str, Dict[int, str]]:
        return {
            "x": {0: "batch_size"},
            "hi": {1: "batch_size"},
            "ci": {1: "batch_size"},
            "dec": {0: "batch_size"},
            "ho": {1: "batch_size"},
            "co": {1: "batch_size"},
        }

    def forward(self, x: Tensor, h: Tensor, c: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        ONNX-specific forward with x, state = (h, c) -> x, h, c.
        """
        emb = self.embed(x)
        g, (h, c) = self.lstm(emb.transpose(0, 1), (h, c))
        return (g.transpose(0, 1), h, c)


class RNNTHead(nn.Module):
    """
    RNN-Transducer Head Module.
    This module combines the decoder and joint network components of the
    RNN-Transducer architecture.
    """

    def __init__(self, decoder: Dict[str, int], joint: Dict[str, int]):
        super().__init__()
        self.decoder = RNNTDecoder(**decoder)
        self.joint = RNNTJoint(**joint)


class RNNTAdvance(nn.Module):

    def __init__(self, model):
        super().__init__()
        self.heads = model.heads
        self.vocab_size = max(
            (head.decoder.embed.num_embeddings for head in self.heads.values())
        )
        self.max_symbols = min((dec.max_symbols for dec in model.decodings.values()))

    def _pad_vocab(self, value, fill=0.0):
        return nn.functional.pad(
            value, (0, self.vocab_size - value.size(-1)), value=fill
        )

    def forward(self, projected, lengths, position, previous, repeats, hidden, cell):
        lstms = [head.decoder.lstm for head in self.heads.values()]
        joints = [head.joint for head in self.heads.values()]
        weights = torch.stack(
            [torch.cat((m.weight_ih_l0, m.weight_hh_l0), 1).T for m in lstms]
        )
        bias = torch.stack([m.bias_ih_l0 + m.bias_hh_l0 for m in lstms])[:, None]
        embeddings = torch.stack(
            [self._pad_vocab(h.decoder.embed.weight.T).T for h in self.heads.values()]
        )
        pred_weights = torch.stack([joint.pred.weight.T for joint in joints])
        pred_bias = torch.stack([joint.pred.bias for joint in joints])[:, None]
        output = [joint.joint_net[1] for joint in joints]
        join_weights = torch.stack(
            [self._pad_vocab(layer.weight.T) for layer in output]
        )
        join_bias = torch.stack(
            [self._pad_vocab(layer.bias, -torch.inf) for layer in output]
        )[:, None]
        blank = position.new_tensor(
            [head.decoder.blank_id for head in self.heads.values()]
        )[:, None]
        offsets = torch.arange(8, device=position.device)
        tokens = []
        for _ in range(4):
            frames = position[..., None] + offsets
            index = torch.minimum(frames, (lengths - 1).clamp_min(0)[None, :, None])
            window = projected.gather(
                2, index[..., None].expand(-1, -1, -1, projected.size(-1))
            )
            embed = embeddings.gather(
                1, previous[..., None].expand(-1, -1, embeddings.size(-1))
            )
            embed = embed.masked_fill((previous == blank)[..., None], 0)
            i, f, g, o = (torch.cat((embed, hidden), -1) @ weights + bias).split(
                [weights.shape[-1] // 4] * 4, dim=-1
            )
            next_cell = f.sigmoid() * cell + i.sigmoid() * g.tanh()
            next_hidden = o.sigmoid() * next_cell.tanh()
            pred = next_hidden @ pred_weights + pred_bias
            joined = (
                (window + pred.unsqueeze(2))
                .relu()
                .reshape(projected.size(0), -1, pred.size(-1))
            )
            labels = (joined @ join_weights + join_bias).argmax(-1).reshape_as(index)
            valid = (labels != blank[..., None]) & (frames < lengths[None, :, None])
            emitted = valid.any(-1)
            delta = torch.where(valid, 8 - offsets, 0).argmax(-1)
            symbol = labels.gather(-1, delta[..., None])[..., 0]
            repeats = torch.where(delta == 0, repeats + 1, 1)
            advance = repeats >= self.max_symbols
            position = torch.where(
                emitted, position + delta + advance.long(), position + 8
            )
            repeats = torch.where(emitted & ~advance, repeats, 0)
            previous = torch.where(emitted, symbol, previous)
            hidden = torch.where(emitted[..., None], next_hidden, hidden)
            cell = torch.where(emitted[..., None], next_cell, cell)
            tokens.append(torch.where(emitted, symbol, -1))
        return (position, previous, repeats, hidden, cell, torch.stack(tokens))


class RNNTDecodeExport(nn.Module):

    def __init__(self, model, example):
        super().__init__()
        head = next(iter(model.heads.values()))
        self.register_buffer(
            "blank",
            example.new_tensor(
                [[head.decoder.blank_id] for head in model.heads.values()],
                dtype=torch.long,
            ),
        )
        self.hidden_size = head.decoder.pred_hidden
        self.joint_size = head.joint.enc.out_features
        self.num_heads = len(model.heads)
        step = RNNTAdvance(model)
        self.max_symbols = step.max_symbols
        projected, lengths = self.input_example(example)
        self.step = torch.jit.trace(
            step,
            (projected, lengths, *self.initial_state(projected)),
            check_trace=False,
        )

    def initial_state(self, projected):
        position = torch.zeros_like(projected[:, :, 0, 0], dtype=torch.long)
        hidden = projected.new_zeros(
            (position.size(0), position.size(1), self.hidden_size)
        )
        return (position, position + self.blank, position, hidden, hidden)

    def forward(self, projected, lengths):
        _, previous, _, hidden, cell = self.initial_state(projected)
        return self.decode(projected, lengths, previous, hidden, cell)[0]

    def decode(self, projected, lengths, previous, hidden, cell):
        position = torch.zeros_like(previous)
        repeats = position
        limit = projected.size(2) * (self.max_symbols + 1)
        tokens = position.new_full((limit + 3, position.size(0), position.size(1)), -1)
        start = 0
        while start < limit and bool(torch.any(position < lengths)):
            position, previous, repeats, hidden, cell, labels = self.step(
                projected, lengths, position, previous, repeats, hidden, cell
            )
            indices = (torch.arange(4, device=position.device) + start).view(4, 1, 1)
            tokens = tokens.scatter(0, indices.expand_as(labels), labels.long())
            start += 4
        return (tokens, previous, hidden, cell)

    def input_example(self, example):
        return (
            example.new_zeros((self.num_heads, 2, 16, self.joint_size)),
            example.new_full((2,), 16, dtype=torch.long),
        )

    def dynamic_axes(self):
        return {
            "projected": {1: "batch", 2: "frames"},
            "lengths": {0: "batch"},
            "tokens": {0: "steps", 2: "batch"},
        }


class Tokenizer:
    """
    Tokenizer for converting between text and token IDs.
    The tokenizer can operate either character-wise or using a pre-trained
    SentencePiece model.
    """

    def __init__(self, vocab: List[str], model_path: Optional[str] = None):
        self.charwise = model_path is None
        if self.charwise:
            self.vocab = vocab
        else:
            self.model = SentencePieceProcessor()
            self.model.load(model_path)

    def decode(self, tokens: List[int]) -> str:
        """
        Convert a list of token IDs back to a string.
        """
        if self.charwise:
            return "".join((self.vocab[tok] for tok in tokens))
        return self.model.decode(tokens)

    def __len__(self):
        """
        Get the total number of tokens in the vocabulary.
        """
        return len(self.vocab) if self.charwise else len(self.model)

    def id_to_str(self, token_id: int) -> str:
        """
        Convert a single token ID to its string representation.
        """
        if self.charwise:
            return self.vocab[token_id]
        return self.model.IdToPiece(token_id)


class CTCGreedyDecoding:
    """
    Class for performing greedy decoding of CTC outputs.
    """

    def __init__(self, vocabulary: List[str], model_path: Optional[str] = None):
        self.tokenizer = Tokenizer(vocabulary, model_path)
        self.blank_id = len(self.tokenizer)

    @torch.inference_mode()
    def decode(
        self, head: "CTCHead", encoded: Tensor, lengths: Tensor, states=None
    ) -> List[Tuple[str, List[int], List[int]]]:
        """
        CTC greedy decode: returns (text, token_ids, token_frames) per sample.
        Token frames are time indices (0..T-1) where a token is emitted.
        """
        log_probs = head(encoder_output=encoded)
        if log_probs.ndim == 2:
            return self.decode_labels(log_probs, lengths, states)
        C = log_probs.shape[-1]
        assert (
            C == len(self.tokenizer) + 1
        ), f"Num classes {C} != len(vocab)+1 {len(self.tokenizer) + 1}"
        labels = log_probs.argmax(dim=-1)
        return self.decode_labels(labels, lengths, states)

    def decode_labels(self, labels: Tensor, lengths: Tensor, states=None):
        labels = labels.cpu()
        B, T = labels.shape
        lengths = lengths.cpu().clamp(min=0, max=T)
        skip_mask = labels != self.blank_id
        if states is not None and T:
            previous = labels.new_tensor(
                [
                    self.blank_id if state.previous is None else state.previous
                    for state in states
                ]
            )
            skip_mask[:, 0] &= labels[:, 0] != previous
        skip_mask[:, 1:] &= labels[:, 1:] != labels[:, :-1]
        time = torch.arange(T, device=labels.device)[None, :]
        skip_mask &= time < lengths[:, None]
        idx = skip_mask.nonzero(as_tuple=False)
        batch_idx = idx[:, 0]
        token_frames_flat = idx[:, 1]
        token_ids_flat = labels[skip_mask]
        counts = torch.bincount(batch_idx, minlength=B).tolist()
        ids_splits = token_ids_flat.split(counts)
        fr_splits = token_frames_flat.split(counts)
        results = []
        for index, (ids, frames) in enumerate(zip(ids_splits, fr_splits)):
            tokens, positions = (ids.tolist(), frames.tolist())
            if states is not None:
                state = states[index]
                state.tokens.extend(tokens)
                state.frames.extend((frame + state.frame_offset for frame in positions))
                count = int(lengths[index])
                if count:
                    state.previous = int(labels[index, count - 1])
                state.frame_offset += count
            results.append((self.tokenizer.decode(tokens), tokens, positions))
        return results


class RNNTGreedyDecoding:
    """
    Class for performing greedy decoding of RNN-T outputs.
    """

    def __init__(
        self,
        vocabulary: Optional[List[str]] = None,
        model_path: Optional[str] = None,
        max_symbols_per_step: int = 10,
    ):
        self.tokenizer = Tokenizer(vocabulary or [], model_path)
        self.blank_id = len(self.tokenizer)
        self.max_symbols = max_symbols_per_step

    @staticmethod
    def _cat_states(states):
        """Pack per-sample LSTM states into batched (h, c)."""
        hs = [s[0] for s in states]
        cs = [s[1] for s in states]
        return (torch.cat(hs, dim=1), torch.cat(cs, dim=1))

    @staticmethod
    def _split_state(state):
        """Unpack batched (h, c) into per-sample states."""
        h, c = state
        b = h.shape[1]
        return [(h[:, i : i + 1], c[:, i : i + 1]) for i in range(b)]

    @torch.inference_mode()
    def decode(
        self, head: "RNNTHead", encoded: Tensor, enc_len: Tensor, states=None
    ) -> List[Tuple[str, List[int], List[int]]]:
        """
        RNN-T greedy decode: returns (text, token_ids, token_frames) per sample.
        Token frames are encoder time indices where tokens are emitted.
        """
        x = encoded.transpose(1, 2)
        B, T, _ = x.shape
        device = x.device
        hyps: List[List[int]] = [[] for _ in range(B)]
        token_frames: List[List[int]] = [[] for _ in range(B)]
        last_label = (
            [state.previous for state in states] if states is not None else [None] * B
        )
        dec_state = (
            [state.hidden for state in states] if states is not None else [None] * B
        )
        prediction = (
            [state.prediction for state in states] if states is not None else [None] * B
        )
        prediction_hidden = (
            [state.prediction_hidden for state in states]
            if states is not None
            else [None] * B
        )

        def predict_batch(batch_idx: List[int], fresh: bool):
            if fresh:
                g, hidden = head.decoder.predict(None, None, batch_size=len(batch_idx))
            else:
                labels = torch.tensor(
                    [[last_label[i]] for i in batch_idx], device=device
                )
                state = self._cat_states([dec_state[i] for i in batch_idx])
                g, hidden = head.decoder.predict(
                    labels, state, batch_size=len(batch_idx)
                )
            for i, value, hidden_part in zip(
                batch_idx, g.split(1), self._split_state(hidden)
            ):
                prediction[i] = value
                prediction_hidden[i] = hidden_part

        window = 8 if getattr(head.joint, "supports_frame_windows", False) else 1
        offsets = torch.arange(window, device=device)
        enc_len = enc_len.cpu()
        limits = enc_len.clamp(max=T).tolist()
        positions = [0] * B
        repeats = [0] * B
        active = [i for (i, limit) in enumerate(limits) if limit > 0]
        while active and self.max_symbols > 0:
            missing = [i for i in active if prediction[i] is None]
            fresh = [i for i in missing if last_label[i] is None]
            stateful = [i for i in missing if last_label[i] is not None]
            if fresh:
                predict_batch(fresh, fresh=True)
            if stateful:
                predict_batch(stateful, fresh=False)
            rows = torch.tensor(active, device=device)
            start = torch.tensor([positions[i] for i in active], device=device)
            frames = (start[:, None] + offsets).clamp_max(T - 1)
            features = x[rows[:, None], frames]
            predicted = torch.cat([prediction[i] for i in active])
            labels = head.joint.joint(features, predicted)[:, :, 0, :].argmax(-1)
            for i, labels_row in zip(active, labels.tolist()):
                count = min(window, limits[i] - positions[i])
                for delta, token in enumerate(labels_row[:count]):
                    if token != self.blank_id:
                        break
                else:
                    positions[i] += count
                    repeats[i] = 0
                    continue
                positions[i] += delta
                repeats[i] = 1 if delta else repeats[i] + 1
                hyps[i].append(token)
                token_frames[i].append(positions[i])
                last_label[i] = token
                dec_state[i] = prediction_hidden[i]
                prediction[i] = prediction_hidden[i] = None
                if repeats[i] >= self.max_symbols:
                    positions[i] += 1
                    repeats[i] = 0
            active = [i for i in active if positions[i] < limits[i]]
        if states is not None:
            for index, state in enumerate(states):
                state.tokens.extend(hyps[index])
                state.frames.extend(
                    (frame + state.frame_offset for frame in token_frames[index])
                )
                if last_label[index] is not None:
                    state.previous = last_label[index]
                state.hidden = dec_state[index]
                state.prediction = prediction[index]
                state.prediction_hidden = prediction_hidden[index]
                state.frame_offset += int(enc_len[index])
        return [
            (self.tokenizer.decode(h), h, tf) for (h, tf) in zip(hyps, token_frames)
        ]


def tokens_to_transcription(tokenizer, token_ids, token_frames, frame_shift=None):
    """Decode tokens with optional word timestamps on the supplied frame grid."""
    return TranscriptionResult(
        text=tokenizer.decode(token_ids),
        words=(
            frames_to_words(tokenizer, token_ids, token_frames, frame_shift)
            if frame_shift is not None
            else None
        ),
    )


def compute_frame_shift(audio_length_samples: int, seq_len: int) -> float:
    """Compute frame shift (seconds per encoder frame)."""
    return audio_length_samples / SAMPLE_RATE / seq_len


def frames_to_words(
    tokenizer: Tokenizer,
    token_ids: List[int],
    token_frames: List[int],
    frame_shift: float,
) -> List[Word]:
    """
    Convert token-level frame indices to word-level timestamps.
    Groups tokens into words at word boundaries (space or sentencepiece '▁' prefix).
    """
    words: List[Word] = []
    current_chars: List[str] = []
    current_frames: List[int] = []

    def commit():
        if not current_chars:
            return
        text = "".join(current_chars).strip()
        if not text:
            current_chars.clear()
            current_frames.clear()
            return
        start = current_frames[0] * frame_shift
        end = (current_frames[-1] + 1) * frame_shift
        words.append(Word(text=text, start=start, end=end))
        current_chars.clear()
        current_frames.clear()

    for token_id, frame in zip(token_ids, token_frames):
        char = tokenizer.id_to_str(token_id)
        if char.startswith("▁"):
            commit()
            char = char[1:]
        elif char == " ":
            commit()
            continue
        current_chars.append(char)
        current_frames.append(frame)
    commit()
    return words


"Language tags and checkpoint-compatible conditioning layers."


class LanguageEmbedding(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.languages = tuple(cfg["languages"])
        self.slots = {code: i + 1 for (i, code) in enumerate(self.languages)}
        self.slots["auto"] = 0
        self.default = cfg.get("default_tag")
        self.weight = nn.Parameter(torch.empty(cfg["num_slots"], cfg["embedding_dim"]))
        if cfg.get("init") == "zeros":
            nn.init.zeros_(self.weight)
        else:
            nn.init.normal_(self.weight, std=cfg.get("init_std", 0.02))

    def _vector(self, tag):
        if not isinstance(tag, Mapping):
            values = (
                json.loads(tag)
                if isinstance(tag, str) and tag.startswith("[")
                else [tag] if isinstance(tag, str) else tag
            )
            tag = {
                code: 1.0
                for value in values
                for code in value.strip().lower().split("-")
            }
        vector = self.weight.new_zeros(self.weight.shape[0])
        for code, value in tag.items():
            code = code.strip().lower()
            vector[self.slots["kk" if code == "kz" else code]] += float(value)
        return vector / vector.sum()

    def encode_tags(self, language, batch_size=1):
        language = self.default if language is None else language
        if language is None:
            raise ValueError("This model requires an explicit language")
        tags = (
            [language] * batch_size
            if isinstance(language, (str, Mapping))
            else language
        )
        return torch.stack([self._vector(tag) for tag in tags])

    def forward(self, language, batch_size=1):
        return self.forward_for_export(self.encode_tags(language, batch_size))

    def forward_for_export(self, vectors):
        return (vectors.unsqueeze(-1) * self.weight.unsqueeze(0)).sum(1)


class LanguageFiLM(nn.Module):

    def __init__(self, widths, embedding_dim, cfg):
        super().__init__()
        every = cfg.get("every_n", 4)
        placement = cfg.get("placement", "every_n")
        layers = range(len(widths))
        if placement == "custom":
            layers = cfg["layers"]
        elif placement != "all":
            layers = range(every - 1, len(widths), every)
        self.projections = nn.ModuleDict(
            {str(i): nn.Linear(embedding_dim, 2 * widths[i]) for i in layers}
        )
        for projection in self.projections.values():
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def forward(self, hidden, index, embedding):
        if str(index) not in self.projections:
            return hidden
        gamma, beta = (
            self.projections[str(index)](embedding.to(hidden.dtype))
            .unsqueeze(1)
            .chunk(2, -1)
        )
        return hidden * (1 + gamma) + beta


class LanguageLateFusion(nn.Module):

    def __init__(self, width, embedding_dim, cfg):
        super().__init__()
        self.kernel = nn.Sequential(
            nn.Linear(width + embedding_dim, cfg.get("hidden", 2048)),
            nn.ReLU(),
            nn.Dropout(cfg.get("dropout", 0.0)),
            nn.Linear(cfg.get("hidden", 2048), width),
        )
        nn.init.zeros_(self.kernel[-1].weight)
        nn.init.zeros_(self.kernel[-1].bias)

    def forward(self, encoded, embedding):
        with torch.autocast(device_type=encoded.device.type, enabled=False):
            encoded = encoded.float()
            frames = encoded.transpose(1, 2)
            language = embedding.float().unsqueeze(1).expand(-1, frames.shape[1], -1)
            return encoded + self.kernel(torch.cat((frames, language), -1)).transpose(
                1, 2
            )


def normalize_raw_text(text: str, language: Optional[str] = None) -> str:
    """
    Script-agnostic normalization: lowercase, collapse whitespace,
    replace punctuation with spaces, and drop other symbols.

    Word-internal apostrophes are preserved (e.g. ``don't`` stays ``don't``).
    Apostrophe variants are normalized to ASCII ``'``.
    Standalone quotes are replaced with spaces.
    """
    if language == "az":
        text = text.replace("I", "ı").replace("İ", "i")
    text = text.replace("ё", "е").replace("Ё", "Е").lower()
    for quote in ("’", "‘", "ʻ", "ʼ"):
        text = text.replace(quote, "'")
    out = []
    for i, c in enumerate(text):
        if c == "'":
            if (
                0 < i < len(text) - 1
                and text[i - 1].isalnum()
                and text[i + 1].isalnum()
            ):
                out.append(c)
            else:
                out.append(" ")
        elif c.isalnum() or c.isspace():
            out.append(c)
        elif unicodedata.category(c).startswith("P") and c not in "՛՜՞":
            out.append(" ")
    return " ".join("".join(out).split())


def _namespace_onnx_external_data(path):
    """Keep exported graphs from overwriting each other's external weights."""
    try:
        import onnx
        from onnx.external_data_helper import _get_all_tensors
    except ImportError as error:
        raise ImportError("Install onnx for ONNX export") from error
    graph = onnx.load(path, load_external_data=False)
    locations = {}
    for tensor in _get_all_tensors(graph):
        for entry in tensor.external_data:
            if entry.key == "location":
                location = entry.value
                if location not in locations:
                    target = Path(location).with_name(
                        f"{path.stem}_{Path(location).name}"
                    )
                    (path.parent / location).replace(path.parent / target)
                    locations[location] = str(target)
                entry.value = locations[location]
    if locations:
        onnx.save(graph, path)


def onnx_converter(
    model_name: str,
    module: torch.nn.Module,
    out_dir: str,
    inputs: Optional[Tuple[Tensor, ...]] = None,
    input_names: Optional[List[str]] = None,
    output_names: Optional[List[str]] = None,
    dynamic_axes: Optional[
        Union[Dict[str, List[int]], Dict[str, Dict[int, str]]]
    ] = None,
    opset_version: int = 17,
    export_dtype: Optional[torch.dtype] = torch.float32,
):
    """
    Export a submodule to ONNX: casts inputs and ``module`` to ``export_dtype``
    for tracing, then restores the module to float32 via ``module.float()`` so
    the model stays usable.
    With ``export_dtype=None``, preserve existing module and input dtypes instead.
    """
    if inputs is None:
        inputs = module.input_example()
    if input_names is None:
        input_names = module.input_names()
    if output_names is None:
        output_names = module.output_names()
    inputs = tuple(
        (
            (
                x.to(export_dtype)
                if export_dtype is not None and x.dtype == torch.float32
                else x
            )
            for x in inputs
        )
    )
    Path(out_dir).mkdir(exist_ok=True, parents=True)
    out_path = str(Path(out_dir) / f"{model_name}.onnx")
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore", category=UserWarning)
        warnings.simplefilter("ignore", category=TracerWarning)
        torch.onnx.export(
            module.to(export_dtype) if export_dtype is not None else module,
            inputs,
            out_path,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
            dynamo=False,
        )
    _namespace_onnx_external_data(Path(out_path))
    print(f"Successfully ported onnx {model_name} to {out_path}.")
    if export_dtype is not None:
        module.float()


def _state_schema(tensors):
    return [
        dict(shape=list(value.shape), dtype=str(value.dtype).removeprefix("torch."))
        for value in tensors
    ]


def export_onnx(
    model,
    dir_path=".",
    dtype=torch.float32,
    future_context_ms=None,
    streaming=False,
    dynamic_context=None,
):
    """Prepare an export-only model copy and delegate graph composition."""
    dual = hasattr(model, "heads")
    model = copy.deepcopy(model).float().eval()
    if dual:
        model.encoder.to(dtype=dtype)
        return model._to_onnx(
            dir_path, dtype, future_context_ms, streaming, dynamic_context
        )
    model._to_onnx(dir_path, dtype)
    omegaconf.OmegaConf.save(model.cfg, f"{dir_path}/{model.cfg.model_name}.yaml")


def _export_advance(model, directory, name, example):
    decoder = RNNTDecodeExport(model, example.float())
    onnx_converter(
        name,
        torch.jit.script(decoder),
        str(directory),
        decoder.input_example(example.float()),
        ["projected", "lengths"],
        ["tokens"],
        decoder.dynamic_axes(),
    )


def _export_heads(model, directory, model_name=None, *, frame_windows=False):
    for name, head in model.heads.items():
        prefix = f"{model_name or model.cfg.model_name}_{name}"
        parts = (
            {"ctc": head}
            if hasattr(head, "decoder_layers")
            else {"decoder": head.decoder, "joint": head.joint}
        )
        for part, module in parts.items():
            axes = module.dynamic_axes()
            if frame_windows and part == "joint":
                axes["enc"][2] = axes["joint"][1] = "frames"
            onnx_converter(
                f"{prefix}_{part}", module, str(directory), dynamic_axes=axes
            )


def _save_onnx_config(model, directory, future_context_ms=None, model_name=None):
    directory = Path(directory)
    cfg = model.cfg
    cfg.model_name = model_name or model.cfg.model_name
    cfg.onnx_future_context_ms = future_context_ms
    cfg.onnx_default_language = model.default_language
    for name, decoding in model.decodings.items():
        path = cfg.decodings[name].get("model_path")
        if path:
            target = f"{cfg.model_name}_{name}_tokenizer.model"
            shutil.copyfile(path, directory / target)
            cfg.decodings[name].model_path = target
    omegaconf.OmegaConf.save(cfg, directory / f"{cfg.model_name}.yaml")


def _export_streaming(model, directory, future_context_ms, dynamic_context):
    contexts = {int(c.future_context_ms): c for c in model.cfg.streaming.contexts}
    milliseconds = max(contexts) if future_context_ms is None else future_context_ms
    context = contexts[milliseconds]
    factor = model.encoder.subsampling_factor
    frame_ms = model.encoder.frame_shift_ms
    chunk, left = (int(milliseconds / frame_ms), int(context.left_context))
    encoder, device = (model.encoder, model._device)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    base_name = re.sub("_(?:\\d+ms|dynamic)$", "", model.cfg.model_name)
    prefix = (
        f"{base_name}_dynamic" if dynamic_context else f"{base_name}_{milliseconds}ms"
    )
    manifest = dict(model_name=prefix, future_context_ms=milliseconds)
    warm = encoder.create_stream_state(chunk, left)
    example = torch.zeros(
        1,
        model.cfg.preprocessor.features,
        factor * (left + chunk),
        device=device,
        dtype=next(encoder.parameters()).dtype,
    )
    lengths = torch.tensor([example.shape[-1]], device=device)
    kwargs = {}
    if model.language_embedding is not None:
        kwargs["lang_embedding"] = model.language_embedding.weight.new_zeros(
            1, model.language_embedding.weight.shape[1]
        )
    with (
        torch.no_grad(),
        torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda"
            and next(encoder.parameters()).dtype == torch.float16,
        ),
    ):
        encoder(example, lengths, state=warm, final=True, **kwargs)
    states = [
        torch.zeros_like(value) for layer in warm.layers for value in layer.tensors()
    ]
    example = example[:, :, : chunk * factor]
    lengths = torch.tensor([example.shape[-1]], device=device)
    front = [torch.zeros_like(value) for value in warm.frontend]
    name = f"{prefix}_stream_frontend"
    saved_forward = encoder.forward
    setattr(encoder, "forward", encoder.forward_frontend_for_export)
    manifest["batched"] = False

    def export(name, module, inputs, names, outputs, axes):
        onnx_converter(
            name,
            module,
            str(directory),
            inputs,
            names,
            outputs,
            axes,
            export_dtype=None,
        )

    export(
        name,
        encoder,
        (example, lengths, *front),
        ["features", "feature_lengths", *[f"front_{i}" for i in range(len(front))]],
        [
            "pre_encoded",
            "encoded_lengths",
            *[f"next_front_{i}" for i in range(len(front))],
        ],
        {"features": {2: "mel_frames"}, "pre_encoded": {1: "frames"}},
    )
    setattr(encoder, "forward", saved_forward)
    frontend = dict(file=name + ".onnx", states=_state_schema(front))
    encoder._onnx_context = (chunk, left, dynamic_context)
    encoder._onnx_caches = states
    setattr(model, "forward", model.forward_for_export)
    name = f"{prefix}_stream_step"
    export(
        name,
        model,
        encoder.input_example(),
        encoder.input_names(),
        encoder.output_names(),
        encoder.dynamic_axes(),
    )
    encoder._onnx_context = dict(chunk=chunk, left_context=left)
    heads = tuple(getattr(model, "heads", {}).values())
    fused = bool(heads) and (
        all((isinstance(head, CTCHead) for head in heads))
        or all((isinstance(head, RNNTHead) for head in heads))
    )
    whole = DualASRExport(model) if fused else None
    if whole is not None:
        model.cfg.onnx_fc = list(model.heads)
    whole_name = f"{prefix}_encoder"
    onnx_converter(
        whole_name,
        whole if whole is not None else model,
        str(directory),
        encoder.input_example(batch_size=2, seqlen=96),
        encoder.input_names(),
        whole.output_names if whole is not None else encoder.output_names(),
        whole.dynamic_axes() if whole is not None else encoder.dynamic_axes(),
        export_dtype=None,
    )
    if whole is not None and (not whole.ctc):
        _export_advance(model, directory, f"{prefix}_advance", example)
        manifest["advance"] = dict(file=f"{prefix}_advance.onnx")
    manifest["whole"] = dict(file=whole_name + ".onnx")
    manifest.update(
        subsampling_factor=factor,
        frame_shift_ms=frame_ms,
        encoder_dim=encoder.feat_out,
        frontend=frontend,
        step=dict(file=name + ".onnx"),
        states=_state_schema(states),
    )
    for filename in (f"{prefix}.streaming.json", "streaming.json"):
        (directory / filename).write_text(json.dumps(manifest, indent=2) + "\n")
    _export_heads(model, directory, prefix, frame_windows=True)
    _save_onnx_config(model, directory, milliseconds, prefix)
    return prefix


"Stateful packet inference for mono audio. Call flush() at utterance end."


@dataclass
class ZapformerLayerStreamState:
    query: Optional[Tensor] = None
    value: Optional[Tensor] = None
    mean: Optional[Tensor] = None
    convolution: Optional[Tensor] = None
    has_convolution: bool = True

    def tensors(self):
        if self.has_convolution:
            return (self.query, self.value, self.mean, self.convolution)
        return (self.query, self.value)

    def restore(self, values: Iterator[Tensor]) -> None:
        self.query = next(values)
        self.value = next(values)
        if self.has_convolution:
            self.mean = next(values)
            self.convolution = next(values)


class LayerStreamState(Protocol):
    def tensors(self) -> Iterable[Optional[Tensor]]: ...

    def restore(self, values: Iterator[Tensor]) -> None: ...


@dataclass
class EncoderStreamState:
    pending: Optional[Tensor] = None
    position: int = 0
    valid: Any = None
    chunk_size: int = 16
    left_context: int = 32
    frontend: List[Tensor] = field(default_factory=list)
    layers: List[LayerStreamState] = field(default_factory=list)

    def tensors(self):
        return tuple((value for layer in self.layers for value in layer.tensors()))

    def restore(self, values: Iterable[Tensor]) -> None:
        values = iter(values)
        for layer in self.layers:
            layer.restore(values)

    def take_ready(self, x, size, final, axis=1):
        self.pending = x if self.pending is None else torch.cat((self.pending, x), axis)
        total = self.pending.shape[axis]
        count = total if final else total // size * size if size else 0
        ready = self.pending.narrow(axis, 0, count)
        self.pending = self.pending.narrow(axis, count, total - count).clone()
        return (ready, count)


@dataclass
class DecoderStreamState:
    previous: Optional[int] = None
    hidden: Optional[Union[Tensor, Tuple[Tensor, Tensor]]] = None
    frame_offset: int = 0
    tokens: List[int] = field(default_factory=list)
    frames: List[int] = field(default_factory=list)
    published: str = ""
    published_words: int = 0
    prediction: Optional[Tensor] = None
    prediction_hidden: Optional[Tuple[Tensor, Tensor]] = None


def decode_frames(head, decoding, encoded: Tensor, state: DecoderStreamState):
    decoding.decode(
        head,
        encoded,
        encoded.new_tensor([encoded.shape[-1]], dtype=torch.long),
        [state],
    )


class GigaAMStreaming(nn.Module):
    """Transcribe one mono stream using a saved context in milliseconds."""

    def __init__(
        self,
        model: Any,
        future_context_ms: Optional[int] = None,
        language=None,
        word_timestamps: bool = False,
    ):
        """Publish completed words on an absolute frame grid when enabled."""
        super().__init__()
        self.model = model.eval()
        frontend = getattr(self.model.encoder, "frontend", None)
        if getattr(frontend, "subsampling_type", None) == "conv2d":
            raise ValueError("Streaming requires Conv1d subsampling.")
        if getattr(self.model.preprocessor, "center", False):
            raise ValueError("Streaming requires a center=False feature extractor.")
        self._language = language
        self.word_timestamps = word_timestamps
        self._decoders = (
            {name: (model.heads[name], model.decodings[name]) for name in model.heads}
            if hasattr(model, "heads")
            else {"": (model.head, model.decoding)}
        )
        contexts = model.cfg.get("streaming", {}).get("contexts", [])
        self._contexts = {context["future_context_ms"]: context for context in contexts}
        self._configure_audio(model.cfg)
        self._configure_context(
            max(self._contexts) if future_context_ms is None else future_context_ms
        )
        self.reset_state()

    def _configure_audio(self, cfg):
        mel = self.model.preprocessor.featurizer[0]
        spec = mel.spectrogram
        self.sample_rate = int(cfg.preprocessor.sample_rate)
        self._nfft, self._hop = (spec.n_fft, spec.hop_length)
        self._frame_ms = self.model.encoder.frame_shift_ms

    def to_onnx(self, dir_path=".", dtype=torch.float32, dynamic_context=True):
        return self.model.to_onnx(
            dir_path,
            dtype,
            self.future_context_ms,
            streaming=True,
            dynamic_context=dynamic_context,
        )

    @property
    def future_context_ms(self):
        return int(self._chunk_size * self._frame_ms)

    @property
    def supported_future_context_ms(self):
        return tuple(sorted(self._contexts))

    def _configure_context(self, value):
        context = self._contexts[value]
        self._chunk_size = int(value / self._frame_ms)
        self._left_context = context["left_context"]
        self.model.encoder.chunk_size = self._chunk_size

    def set_future_context_ms(self, value: int):
        self._configure_context(value)
        self.reset_state()

    def set_language(self, language):
        self._language = language
        self.reset_state()

    def reset_state(self):
        self.encoder_state = self.model.encoder.create_stream_state(
            self._chunk_size, self._left_context
        )
        self.decoder_states = {name: DecoderStreamState() for name in self._decoders}
        with torch.inference_mode():
            self._lang_embedding = self.model.encode_language(self._language, 1)
        self._wave: Optional[Tensor] = None
        self._samples = 0
        self._finished = False

    @property
    def decoder_state(self):
        return self.decoder_states[""]

    def _features(self):
        frames = max(0, (self._wave.numel() - self._nfft) // self._hop + 1)
        if not frames:
            return self._wave.new_empty(1, self.model.cfg.preprocessor.features, 0)
        count = (frames - 1) * self._hop + self._nfft
        features, _ = self.model.preprocessor(
            self._wave[:count][None], self._wave.new_tensor([count], dtype=torch.long)
        )
        self._wave = self._wave[frames * self._hop :].clone()
        return features

    @torch.inference_mode()
    def transcribe_partial(
        self, waveform: Tensor, final: bool = False
    ) -> Union[TranscriptionResult, Dict[str, TranscriptionResult]]:
        """Return new text and words; their times are relative to utterance start."""
        if self._finished:
            empty = {
                name: TranscriptionResult("", [] if self.word_timestamps else None)
                for name in self._decoders
            }
            return empty[""] if "" in empty else empty
        features = self._packet_features(waveform)
        device = features.device
        lengths = torch.tensor([features.shape[-1]], device=device)
        dtype = next(self.model.encoder.parameters()).dtype
        with torch.autocast(
            device_type=device.type,
            dtype=dtype if device.type == "cuda" else torch.bfloat16,
            enabled=device.type == "cuda" and dtype != torch.float32,
        ):
            kwargs = (
                {"lang_embedding": self._lang_embedding}
                if self._lang_embedding is not None
                else {}
            )
            encoded, _, self.encoder_state = self.model.encoder(
                features.to(dtype),
                lengths,
                state=self.encoder_state,
                final=final,
                **kwargs,
            )
            if self.model.language_fusion is not None:
                encoded = cast(nn.Module, self.model.language_fusion)(
                    encoded, self._lang_embedding
                )
        if encoded.shape[-1]:
            for name, (head, decoding) in self._decoders.items():
                head_dtype = next(head.parameters(), encoded).dtype
                decode_frames(
                    head, decoding, encoded.to(head_dtype), self.decoder_states[name]
                )
        return self._publish_packet(final)

    def _packet_features(self, waveform):
        device = self.model._device
        waveform = waveform.to(device=device, dtype=torch.float32)
        self._samples += waveform.numel()
        self._wave = (
            waveform if self._wave is None else torch.cat((self._wave, waveform))
        )
        features = self._features()
        return features

    def _publish_packet(self, final):
        self._finished = final
        pieces = {}
        for name, (_, decoding) in self._decoders.items():
            pieces[name] = self._publish(
                decoding.tokenizer, self.decoder_states[name], final
            )
        return pieces[""] if "" in pieces else pieces

    def _publish(self, tokenizer, state, final):
        count = len(state.tokens)
        if self.word_timestamps and (not final):
            for index in range(count - 1, -1, -1):
                piece = tokenizer.id_to_str(state.tokens[index])
                if piece == " " or piece.startswith("▁"):
                    count = index + 1 if piece == " " else index
                    break
            else:
                count = 0
        result = tokens_to_transcription(
            tokenizer,
            state.tokens[:count],
            state.frames[:count],
            self._frame_ms / 1000 if self.word_timestamps else None,
        )
        if result.words is not None:
            result.words = result.words[state.published_words :]
            state.published_words += len(result.words)
            if final:
                for word in result.words:
                    word.end = min(word.end, self._samples / self.sample_rate)
        elif not final:
            result.text = result.text.rstrip("�")
        text = result.text
        result.text = text[len(state.published) :]
        state.published = text
        return result

    def flush(self) -> Union[TranscriptionResult, Dict[str, TranscriptionResult]]:
        """Publish the remaining text and final word."""
        return self.transcribe_partial(torch.empty(0), final=True)


def _stream_tail(x, lengths, width):
    indices = lengths[:, None] + torch.arange(width, device=x.device)
    return x.gather(-1, indices[:, None].expand(-1, x.shape[1], -1))


def _streaming_convolution(x, conv, cache, chunk_size, position, lengths=None):
    """Convolve with cached history and future context bounded by each block."""
    radius = conv.kernel_size[0] // 2
    past = cache.convolution
    if past is None:
        past = x.new_zeros(x.shape[0], x.shape[1], radius)
    joined = torch.cat((past, x), dim=-1)
    cache.convolution = joined[..., -radius:] if radius else joined[..., :0]
    if lengths is not None:
        cache.convolution = _stream_tail(joined, lengths, radius)
    weight, bias = (conv.weight, conv.bias)
    y = F.conv1d(joined, weight[..., : radius + 1], bias, groups=x.shape[1])
    padded = torch.cat((x, torch.zeros_like(past)), dim=-1)
    position = torch.as_tensor(position, device=x.device).reshape(-1, 1, 1)
    phase = (position + torch.arange(x.shape[-1], device=x.device)) % chunk_size
    for j in range(1, radius + 1):
        visible = (phase + j < chunk_size).to(x.dtype)
        y = y + padded[..., j : j + x.shape[-1]] * weight[:, :, radius + j] * visible
    return y


class StreamingEncoder(nn.Module, ABC):
    """Shared native packet execution and encoder export hooks."""

    feat_in: int
    feat_out: int

    def __init__(self):
        super().__init__()
        self.export_language_dim = 0
        self.export_head = False
        self.export_emotion = False
        self._onnx_context = None
        self._onnx_caches: List[Tensor] = []

    @abstractmethod
    def _create_layer_states(self) -> List[LayerStreamState]:
        """Create the architecture's typed layer caches."""

    @property
    def subsampling_factor(self):
        return self.frontend.subsampling_factor

    def _forward_batch(self, signal, lengths, chunk, left, lang_embedding=None):
        state = self.create_stream_state(chunk, left)
        multiple = self.subsampling_factor
        x = F.pad(signal, (0, -signal.shape[-1] % multiple))
        x, lengths = self.frontend(x.transpose(1, 2), lengths, state)
        x = self._prepare_export_features(x)
        encoded = self._forward_chunk(x, lengths, state, lang_embedding)
        original = (
            signal.shape[-1] + self.subsampling_factor - 1
        ) // self.subsampling_factor
        return (encoded[:, :original].transpose(1, 2), lengths)

    def create_stream_state(self, chunk, left):
        return EncoderStreamState(
            chunk_size=chunk, left_context=left, layers=self._create_layer_states()
        )

    @contextmanager
    def onnx_export_mode(self):
        saved = [
            (module, getattr(module, "torch_sdpa_attn"))
            for module in self.modules()
            if hasattr(module, "torch_sdpa_attn")
        ]
        try:
            for module, _ in saved:
                module.torch_sdpa_attn = False
            yield
        finally:
            for module, value in saved:
                module.torch_sdpa_attn = value

    def input_example(self, batch_size: int = 8, seqlen: int = 200):
        parameter = next(self.parameters())
        device, dtype = (parameter.device, parameter.dtype)
        cached = isinstance(self._onnx_context, tuple)
        if cached:
            chunk, left, dynamic = self._onnx_context
            values = [
                torch.zeros(1, chunk, self.feat_out, device=device, dtype=dtype),
                torch.tensor([chunk], device=device),
            ]
            if dynamic:
                values.append(torch.tensor([chunk], device=device))
            values += [
                torch.zeros(1, dtype=torch.long, device=device) for _ in range(2)
            ]
        else:
            features = torch.randn(
                batch_size, self.feat_in, seqlen, device=device, dtype=dtype
            )
            lengths = torch.randint(1, seqlen + 1, (batch_size,), device=device)
            lengths[0] = seqlen
            values = [features, lengths]
            if isinstance(self._onnx_context, dict):
                values.append(
                    torch.tensor([self._onnx_context["chunk"]], device=device)
                )
        if self.export_language_dim:
            language = values[0].new_zeros(
                values[0].shape[0], self.export_language_dim, dtype=torch.float32
            )
            language[:, 0] = 1
            values.append(language)
        return tuple(values + self._onnx_caches if cached else values)

    def input_names(self) -> List[str]:
        cached = isinstance(self._onnx_context, tuple)
        names = (
            ["features", "feature_lengths"]
            if cached or self.export_head
            else ["audio_signal", "length"]
        )
        if cached:
            if self._onnx_context[2]:
                names.append("context_frames")
            names += ["position", "cache_valid"]
        if isinstance(self._onnx_context, dict):
            names.append("context_frames")
        if self.export_language_dim:
            names.append("language_vector")
        if cached:
            names += [f"cache_{i}" for i in range(len(self._onnx_caches))]
        return names

    def output_names(self) -> List[str]:
        if isinstance(self._onnx_context, tuple):
            return [
                "encoded",
                "encoded_lengths",
                "next_position",
                "next_cache_valid",
                *[f"next_cache_{i}" for i in range(len(self._onnx_caches))],
            ]
        if self.export_head:
            return (
                ["probs"] if self.export_emotion else ["log_probs", "encoded_lengths"]
            )
        return ["encoded", "encoded_len"]

    def dynamic_axes(self) -> Optional[Dict[str, Dict[int, str]]]:
        if isinstance(self._onnx_context, tuple):
            return {"features": {1: "frames"}, "encoded": {2: "frames"}}
        inputs, outputs = (self.input_names(), self.output_names())
        axes = {
            inputs[0]: {0: "batch_size", 2: "seq_len"},
            inputs[1]: {0: "batch_size"},
            outputs[0]: {0: "batch_size", 1 if self.export_head else 2: "seq_len"},
        }
        if len(outputs) > 1:
            axes[outputs[1]] = {0: "batch_size"}
        if self.export_language_dim:
            axes["language_vector"] = {0: "batch_size"}
        return axes

    def _prepare_export_features(self, features):
        return features

    def forward_for_export(self, features, lengths, *values, lang_embedding=None):
        """Run the encoder with exported cache tensors."""
        cached = isinstance(self._onnx_context, tuple)
        original = features.shape[1]
        if cached:
            chunk, left, dynamic = self._onnx_context
            if dynamic:
                context, values = (values[0], values[1:])
                features = self._prepare_export_features(features)
                chunk = torch.where(
                    context[0] > 0, context[0], torch._shape_as_tensor(features)[1]
                ).clamp_min(1)
            position, cache_valid, *values = values
        if isinstance(self._onnx_context, dict):
            context = values[0]
            factor = self.subsampling_factor
            frames = (torch._shape_as_tensor(features)[2] + factor - 1) // factor
            chunk = torch.where(context[0] > 0, context[0], frames).clamp_min(1)
            stack_multiple = max(getattr(self, "downsampling_factor", (1,)))
            chunk = (chunk + stack_multiple - 1) // stack_multiple * stack_multiple
            return self._forward_batch(
                features,
                lengths,
                chunk,
                self._onnx_context["left_context"],
                lang_embedding,
            )
        if cached:
            state = self.create_stream_state(chunk, left)
            state.position, state.valid = (position[0], cache_valid[0])
            state.restore(values)
            encoded = self._forward_chunk(
                features, lengths, state, lang_embedding
            ).transpose(1, 2)[..., :original]
            outputs = (
                lengths,
                state.position + lengths,
                (state.valid + lengths).clamp_max(left),
                *state.tensors(),
            )
        else:
            kwargs = (
                {"chunk_size": int(self._onnx_context / self.frame_shift_ms)}
                if self._onnx_context
                else {}
            )
            if lang_embedding is not None:
                kwargs["lang_embedding"] = lang_embedding
            encoded, *outputs = type(self).forward(self, features, lengths, **kwargs)
        return (encoded, *outputs)

    def forward_frontend_for_export(self, features, lengths, *front):
        state = EncoderStreamState(frontend=list(front))
        x, lengths = self.frontend(features.transpose(1, 2), lengths, state)
        return (x, lengths, *state.frontend)

    @torch.inference_mode()
    def _stream_forward(self, signal, lengths, state, final, lang_embedding=None):
        size = self.subsampling_factor * state.chunk_size
        x, count = state.take_ready(signal, size, final, axis=2)
        if not count:
            out = signal.new_empty(1, self.feat_out, 0)
            return (out, lengths.new_zeros(1), state)
        x = F.pad(x, (0, -count % size))
        x, encoded_len = self.frontend(
            x.transpose(1, 2), lengths.new_tensor([count]), state
        )
        x = self._forward_chunk(x, encoded_len, state, lang_embedding)[
            :, : int(encoded_len[0])
        ]
        state.position += x.shape[1]
        return (x.transpose(1, 2), encoded_len, state)


class SwishL(nn.Module):

    def forward(self, x: Tensor) -> Tensor:
        return (
            F.silu(0.639521598815918 * x - 2.087040662765503)
            - 0.021007252857089043 * x
            + 0.2303316444158554
        )


class SwishR(nn.Module):

    def forward(self, x: Tensor) -> Tensor:
        return (
            F.silu(0.683202862739563 * x - 0.31602001190185547)
            - 0.012898006476461887 * x
            + 0.133248575988922
        )


def _zap_activation(name, variant="r"):
    if name.lower() == "silu":
        return nn.SiLU()
    return SwishL() if variant == "l" else SwishR()


class RMSNormTorch(nn.Module):

    def __init__(self, dim: int, eps: float = 1e-06):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        variance = (x * x).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight


class RmsNorm(nn.Module):

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.2))
        self.eps = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: Tensor) -> Tensor:
        x_sq = torch.mean(x * x, dim=-1, keepdim=True) + self.eps * self.eps
        return x * (self.scale / x_sq.sqrt())


class OrthogonalLinear(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, weight_rms: float = 0.3):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels))
        nn.init.normal_(self.weight, std=weight_rms)
        self.weight_scale = in_channels ** (-0.5) / weight_rms

    def forward(self, x: Tensor, transpose: bool = False) -> Tensor:
        weight = self.weight * self.weight_scale
        if transpose:
            weight = weight.t()
        return F.linear(x, weight, None)


class ActivationAndLinear(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, activation="swish"):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels))
        self.bias = nn.Parameter(torch.empty(out_channels))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.zeros_(self.bias)
        self.activation = _zap_activation(activation)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(self.activation(x), self.weight, self.bias)


class RoPETable(nn.Module):

    def __init__(self, dim: int, max_seq_len: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.cos = nn.Parameter(freqs.cos()[None, None, :, :], requires_grad=False)
        self.sin = nn.Parameter(freqs.sin()[None, None, :, :], requires_grad=False)
        self.max_seq_len = max_seq_len

    @staticmethod
    def key(dim: int, max_seq_len: int, base: float = 10000.0) -> str:
        return f"ed{dim}_S{max_seq_len}_b{int(base)}"

    def forward(self, positions: Tensor) -> Tuple[Tensor, Tensor]:
        cos = self.cos.index_select(2, positions)
        sin = self.sin.index_select(2, positions)
        return (cos, sin)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    B, H, S, D = x.shape
    x_pair = x.reshape(B, H, S, D // 2, 2)
    x0 = x_pair[..., 0]
    x1 = x_pair[..., 1]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.stack((y0, y1), dim=-1).reshape(B, H, S, D)


def _zap_tuple(value, count=None):
    values = (
        tuple(map(int, value.split(",")))
        if isinstance(value, str)
        else (value,) if isinstance(value, int) else tuple(value)
    )
    if count is not None:
        if len(values) == 1:
            values *= count
    return values


def _zapformer_conv2d(x, layer, padding=None, native=False):
    if native or not torch.onnx.is_in_onnx_export():
        if padding is None:
            return layer(x)
        return F.conv2d(
            x, layer.weight, layer.bias, layer.stride, padding, groups=layer.groups
        )
    padding = layer.padding if padding is None else padding
    if layer.kernel_size == (1, 1):
        y = F.linear(x.permute(0, 2, 3, 1), layer.weight[:, :, 0, 0], layer.bias)
        return y.permute(0, 3, 1, 2)
    batch, channels, time, freq = x.shape
    kt, kf = layer.kernel_size
    st, sf = layer.stride
    pt, pf = padding
    time = (time + 2 * pt - kt) // st + 1
    freq = (freq + 2 * pf - kf) // sf + 1
    patches = F.unfold(x, layer.kernel_size, padding=padding, stride=layer.stride)
    if layer.groups == 1:
        y = F.linear(patches.transpose(1, 2), layer.weight.flatten(1), layer.bias)
        y = y.transpose(1, 2)
    else:
        weights = layer.weight.reshape(1, channels, kt * kf, 1)
        y = (patches.reshape(batch, channels, kt * kf, -1) * weights).sum(2)
        y = y + layer.bias[None, :, None]
    return y.reshape(batch, layer.out_channels, time, freq)


class ZapformerConvNeXt(nn.Module):

    def __init__(self, channels, causal, activation="swish"):
        super().__init__()
        self.causal = causal
        kernel = 3 if causal else 7
        self.depthwise_conv = nn.Conv2d(
            channels, channels, kernel, groups=channels, padding=0 if causal else 3
        )
        self.pointwise_conv1 = nn.Conv2d(channels, channels * 3, 1)
        self.activation = _zap_activation(activation, "l")
        self.pointwise_conv2 = nn.Conv2d(channels * 3, channels, 1)

    def forward(self, x):
        residual = x
        if self.causal:
            x = F.pad(x, (1, 1, 2, 0))
        x = _zapformer_conv2d(x, self.depthwise_conv)
        x = self.activation(_zapformer_conv2d(x, self.pointwise_conv1))
        return residual + _zapformer_conv2d(x, self.pointwise_conv2)


class ZapformerFrontend(nn.Module):

    def __init__(self, feat_in, dim, channels, causal, activation="swish"):
        super().__init__()
        self.causal = causal
        c1, c2, c3 = channels
        self.conv1 = nn.Conv2d(1, c1, 3, padding=0 if causal else 1)
        self.conv2 = nn.Conv2d(c1, c2, 3, stride=2, padding=(1, 0))
        self.conv3 = nn.Conv2d(c2, c3, 3, stride=2, padding=(1, 0))
        self.subsampling_factor = self.conv2.stride[0] * self.conv3.stride[0]
        self.activation = _zap_activation(activation)
        self.convnext = ZapformerConvNeXt(c3, causal, activation)
        self.out = nn.Linear(c3 * (((feat_in - 1) // 2 - 1) // 2), dim)

    @staticmethod
    def _tail(joined, lengths, width):
        index = lengths[:, None] + torch.arange(width, device=joined.device)
        return joined.gather(
            2, index[:, None, :, None].expand(-1, joined.shape[1], -1, joined.shape[-1])
        )

    def forward(self, x, lengths, state=None):
        native = getattr(self, "_export_native_conv", False)
        valid = torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None]
        x = (x * valid.unsqueeze(-1)).unsqueeze(1)
        caches = []
        for i, conv in enumerate((self.conv1, self.conv2, self.conv3)):
            if state is None:
                x = F.pad(x, (1, 1, 2, 0)) if i == 0 and self.causal else x
                x = _zapformer_conv2d(x, conv)
            else:
                context = 2 if i == 0 else 1
                past = (
                    state.frontend[i]
                    if state.frontend
                    else x.new_zeros(x.shape[0], x.shape[1], context, x.shape[3])
                )
                joined = torch.cat((past, x), 2)
                caches.append(self._tail(joined, lengths, context))
                if native:
                    x = _zapformer_conv2d(joined, conv, (0, int(i == 0)), native=True)
                else:
                    x = _zapformer_conv2d(
                        F.pad(joined, (1, 1, 0, 0)) if i == 0 else joined,
                        conv,
                        padding=(0, 0),
                    )
            x = self.activation(x)
            if i:
                lengths = (lengths + 1) // 2
            valid = torch.arange(x.shape[2], device=x.device)[None] < lengths[:, None]
            x = x * valid[:, None, :, None]
        if state is None:
            x = self.convnext(x)
        else:
            past = (
                state.frontend[3]
                if state.frontend
                else x.new_zeros(x.shape[0], x.shape[1], 2, x.shape[3])
            )
            joined = torch.cat((past, x), 2)
            caches.append(self._tail(joined, lengths, 2))
            conv = self.convnext
            y = (
                _zapformer_conv2d(joined, conv.depthwise_conv, (0, 1), native=True)
                if native
                else _zapformer_conv2d(F.pad(joined, (1, 1, 0, 0)), conv.depthwise_conv)
            )
            y = conv.activation(
                _zapformer_conv2d(y, conv.pointwise_conv1, native=native)
            )
            x = x + _zapformer_conv2d(y, conv.pointwise_conv2, native=native)
            state.frontend = caches
        return (self.out(x.transpose(1, 2).flatten(2)) * valid.unsqueeze(-1), lengths)


class ZapformerAttention(nn.Module):

    def __init__(self, dim, heads, qdim, vdim, dropout):
        super().__init__()
        self.heads, self.qdim, self.vdim = (heads, qdim, vdim)
        self.in_norm = RMSNormTorch(dim)
        self.qk_in_proj = nn.Linear(dim, 2 * heads * qdim)
        self.vg_in_proj = nn.Linear(dim, 3 * heads * vdim)
        self.out_proj = nn.Linear(heads * vdim, dim)
        self.dropout = dropout
        self.torch_sdpa_attn = True

    def forward(self, x_qk, x_vg, cos, sin, mask, offset=0):
        b, t, _ = x_qk.shape
        q, k = self.qk_in_proj(self.in_norm(x_qk)).chunk(2, -1)
        q, k = [
            apply_rope(
                z.reshape(b, t, self.heads, self.qdim).transpose(1, 2),
                cos.to(z.dtype),
                sin.to(z.dtype),
            )
            for z in (q, k)
        ]
        v, gate_in, gate_out = self.vg_in_proj(x_vg).chunk(3, -1)
        v = (v * gate_in.sigmoid()).reshape(b, t, self.heads, self.vdim).transpose(1, 2)
        if self.torch_sdpa_attn:
            all_masked = mask.all(-1, keepdim=True)[:, None]
            out = F.scaled_dot_product_attention(
                q[:, :, offset:].masked_fill(all_masked, 0),
                k,
                v,
                attn_mask=~mask[:, None] | all_masked,
                dropout_p=self.dropout if self.training else 0.0,
            )
        else:
            scores = q[:, :, offset:] * (self.qdim**-0.5) @ k.transpose(-1, -2)
            weights = F.softmax(scores.masked_fill(mask[:, None], -10000.0), dim=-1)
            weights = F.dropout(weights, self.dropout, self.training)
            out = weights @ v
        out = out.transpose(1, 2).reshape(b, t - offset, self.heads * self.vdim)
        return self.out_proj(out * gate_out[:, offset:].sigmoid())


class ZapformerFeedForward(nn.Module):

    def __init__(self, dim, multiple, activation="swish"):
        super().__init__()
        self.in_proj = nn.Linear(dim, dim * multiple)
        self.activation = _zap_activation(activation)
        self.activation_dropout = nn.Dropout(0.05)
        self.out_proj = nn.Linear(dim * multiple, dim)

    def forward(self, x):
        return self.out_proj(self.activation_dropout(self.activation(self.in_proj(x))))


class ZapformerConvolution(nn.Module):

    def __init__(self, dim, kernel, chunk, activation="swish"):
        super().__init__()
        self.chunk, self.context = (chunk, (kernel - 1) // 2)
        self.in_proj = nn.Linear(dim, 2 * dim)
        self.depthwise_conv = nn.Conv1d(
            dim, dim, kernel, groups=dim, padding=0 if chunk > 0 else self.context
        )
        self.weighted_mean = nn.Module()
        self.weighted_mean.weights = nn.Parameter(torch.zeros(dim))
        self.out_proj = ActivationAndLinear(dim, dim, activation)

    def forward(
        self,
        x,
        valid,
        context,
        cache=None,
        cache_len=0,
        chunk_size=None,
        position=0,
        batched=False,
    ):
        chunk_size = self.chunk if chunk_size is None else chunk_size
        x, gate = self.in_proj(x).chunk(2, -1)
        x = x * valid.unsqueeze(-1)
        history = (
            x if cache is None or cache.mean is None else torch.cat((cache.mean, x), 1)
        )
        accum = (
            history.double()
            if cache is None and x.dtype == torch.float64
            else history.float()
        )
        mean = (
            context.to(accum.dtype) @ accum / context.sum(-1, keepdim=True).clamp_min(1)
        )
        mean = mean * self.weighted_mean.weights
        y = x.transpose(1, 2)
        if cache is not None:
            cache.mean = history[:, -cache_len:] if cache_len else history[:, :0]
            lengths = valid.sum(1) if batched else None
            if batched:
                cache.mean = _stream_tail(
                    history.transpose(1, 2), lengths, cache_len
                ).transpose(1, 2)
            y = _streaming_convolution(
                y, self.depthwise_conv, cache, chunk_size, position, lengths
            )
        elif chunk_size > 0:
            b, c, t = y.shape
            y = F.pad(y, (0, -t % chunk_size)).reshape(b, c, -1, chunk_size)
            left = y[..., -self.context :].roll(1, dims=2)
            left = torch.cat((torch.zeros_like(left[:, :, :1]), left[:, :, 1:]), dim=2)
            y = F.pad(torch.cat((left, y), dim=-1), (0, self.context)).transpose(1, 2)
            y = F.conv1d(
                y.reshape(-1, c, chunk_size + 2 * self.context),
                self.depthwise_conv.weight,
                self.depthwise_conv.bias,
                groups=c,
            )
            y = (
                y.reshape(b, -1, c, chunk_size)
                .transpose(1, 2)
                .reshape(b, c, -1)[..., :t]
            )
        else:
            y = F.conv1d(
                y,
                self.depthwise_conv.weight,
                self.depthwise_conv.bias,
                padding=self.context,
                groups=y.shape[1],
            )
        return self.out_proj((y.transpose(1, 2) + mean) * gate.sigmoid())


class ZapformerLayer(nn.Module):

    def __init__(
        self,
        dim,
        heads,
        qdim,
        vdim,
        multiple,
        kernel,
        chunk,
        dropout,
        activation="swish",
    ):
        super().__init__()
        self.feed_forward1 = ZapformerFeedForward(dim, multiple, activation)
        self.feed_forward2 = (
            ZapformerFeedForward(dim, multiple, activation) if kernel > 0 else None
        )
        self.self_attn = ZapformerAttention(dim, heads, qdim, vdim, 0.1)
        self.conv_module = (
            ZapformerConvolution(dim, kernel, chunk, activation) if kernel > 0 else None
        )
        self.norm = RMSNormTorch(dim)
        self.dropout = dropout

    def forward(self, x, cos, sin, valid, allowed, chunk_size=None):
        residual = x
        qk = x
        x = x + F.dropout(self.feed_forward1(x), self.dropout, self.training)
        mask = ~allowed[None] | ~valid[:, None]
        x = x + F.dropout(
            self.self_attn(qk, x, cos, sin, mask), self.dropout, self.training
        )
        if self.conv_module is not None:
            x = x + F.dropout(
                self.conv_module(x, valid, ~mask, chunk_size=chunk_size),
                self.dropout,
                self.training,
            )
        if self.feed_forward2 is not None:
            x = x + F.dropout(self.feed_forward2(x), self.dropout, self.training)
        return self.norm(residual + 0.25 * (x - residual))


class ZapformerStack(nn.Module):

    def __init__(
        self,
        input_dim,
        dim,
        layers,
        heads,
        qdim,
        vdim,
        multiple,
        kernel,
        chunk,
        dropout,
        rope_bank,
        activation="swish",
    ):
        super().__init__()
        self.proj = OrthogonalLinear(input_dim, dim)
        self.layers = nn.ModuleList(
            [
                ZapformerLayer(
                    dim, heads, qdim, vdim, multiple, kernel, chunk, dropout, activation
                )
                for _ in range(layers)
            ]
        )
        self.residual_scales = nn.Parameter(
            torch.tensor([-1.0] + [1.0 / layers] * layers)
        )
        self.input_scale = nn.Parameter(torch.ones(1))
        self.rope_bank = rope_bank

    def forward(self, x, cos, sin, valid, allowed, layer_hook=None, chunk_size=None):
        residual = x
        x = self.proj(x)
        bypass = self.residual_scales[0] * x
        x = self.input_scale * x
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, valid, allowed, chunk_size)
            if layer_hook is not None:
                x = layer_hook(x, i)
            bypass = bypass + self.residual_scales[i + 1] * x
        return residual + self.proj(bypass, transpose=True)


class ZapformerEncoder(StreamingEncoder):
    """Checkpoint-compatible RoPE Zapformer for offline whole-utterance inference.

    Causal checkpoints retain their chunk/window attention and convolution rules.
    All operations support autograd; native training regularizers are not included.
    """

    def __init__(
        self,
        in_channels=64,
        frontend_channels="8,32,128",
        downsampling_factor="1,2,4,2",
        embed_dim=None,
        encoder_dim="320,512,768,512",
        num_encoder_layers="6,8,14,8",
        query_head_dim=None,
        value_head_dim="96,96,96,96",
        num_heads="4,4,4,4",
        feedforward_multiple="4,4,3,4",
        conv_params="31,31,15,31",
        causal=False,
        causal_frontend=False,
        chunk_size=-1,
        window_size=(-1, -1),
        chunk_window=(-1, -1),
        max_seq_len=10000,
        dropout=0.1,
        dual_mode=False,
        activation="swish",
    ):
        super().__init__()
        self.dual_mode = dual_mode
        self.language_film = None
        if dual_mode:
            chunks = _zap_tuple(chunk_size)
            windows = (
                [tuple(w) for w in window_size]
                if not isinstance(window_size[0], int)
                else [tuple(window_size)] * len(chunks)
            )
            self._context_modes = dict(zip(chunks, windows))
            causal, chunk_size, window_size = (False, -1, (-1, -1))
        self.feat_in = in_channels
        self.causal, self.causal_frontend = (causal, causal_frontend)
        self.downsampling_factor = ds = _zap_tuple(downsampling_factor)
        n = len(ds)
        dims, layers, heads, vdims, multiples, kernels = [
            _zap_tuple(v, n)
            for v in (
                encoder_dim,
                num_encoder_layers,
                num_heads,
                value_head_dim,
                feedforward_multiple,
                conv_params,
            )
        ]
        self.layer_dims = [
            dim for (dim, count) in zip(dims, layers) for _ in range(count)
        ]
        qdims = (
            _zap_tuple(query_head_dim, n)
            if query_head_dim is not None
            else tuple((d // h for (d, h) in zip(dims, heads)))
        )
        self.chunk_size = chunk_size if causal else -1
        self.window_size, self.chunk_window = (
            _zap_tuple(window_size),
            _zap_tuple(chunk_window),
        )
        dim = embed_dim or dims[0]
        self.feat_out = dim
        self.encoder_embed = ZapformerFrontend(
            in_channels,
            dim,
            _zap_tuple(frontend_channels, 3),
            causal_frontend,
            activation,
        )
        self.encoder = nn.Module()
        self.encoder.rope_bank = nn.Module()
        self.encoder.rope_bank.tables = nn.ModuleDict(
            {
                RoPETable.key(q, max_seq_len): RoPETable(q, max_seq_len)
                for q in set(qdims)
            }
        )
        self.encoder.encoders = nn.ModuleList(
            [
                ZapformerStack(
                    d * dim,
                    e,
                    l,
                    h,
                    q,
                    v,
                    m,
                    k,
                    self.chunk_size // d if causal else -1,
                    dropout,
                    self.encoder.rope_bank,
                    activation,
                )
                for (d, e, l, h, q, v, m, k) in zip(
                    ds, dims, layers, heads, qdims, vdims, multiples, kernels
                )
            ]
        )
        self.encoder.out_norm = RmsNorm()
        self.qdims, self.max_seq_len = (qdims, max_seq_len)

    def _allowed(self, size, device, chunk, window_size):
        q = torch.arange(size, device=device)[:, None]
        k = q.T
        if chunk <= 0:
            return torch.ones(size, size, device=device, dtype=torch.bool)
        return self._attention_mask(q, k, chunk, window_size)

    def _attention_mask(self, q, k, chunk, window_size=None):
        qc, kc = (q // chunk, k // chunk)
        base_allowed = qc == kc
        allowed = base_allowed
        if window_size is None and self.dual_mode and isinstance(chunk, Tensor):
            for mode, window in self._context_modes.items():
                if mode > 0:
                    allowed = allowed | (chunk == mode) & self._attention_mask(
                        q, k, chunk, window
                    )
            return allowed
        for left, right, query, key in (
            (*(self.window_size if window_size is None else window_size), q, k),
            (*self.chunk_window, qc, kc),
        ):
            if (left, right) != (-1, -1):
                allowed = allowed | (
                    key >= query - left if left >= 0 else torch.ones_like(allowed)
                ) & (key <= query + right if right >= 0 else torch.ones_like(allowed))
        return allowed

    def forward(
        self,
        audio_signal,
        length,
        state: Optional[EncoderStreamState] = None,
        final: bool = False,
        chunk_size=None,
        window_size=None,
        lang_embedding=None,
        left_context=32,
    ):
        chunk = state.chunk_size if state is not None else chunk_size
        if chunk is None:
            chunk = -1 if self.dual_mode else self.chunk_size
        window = self._context_modes[chunk] if self.dual_mode else self.window_size
        if state is not None:
            return self._stream_forward(
                audio_signal, length, state, final, lang_embedding
            )
        if chunk_size is not None and chunk_size > 0:
            return self._forward_batch(
                audio_signal, length, chunk_size, left_context, lang_embedding
            )
        x, length = self.encoder_embed(audio_signal.transpose(1, 2), length)
        original = x.shape[1]
        max_ds = max(self.downsampling_factor)
        x = F.pad(x, (0, 0, 0, -original % max_ds))
        valid = torch.arange(x.shape[1], device=x.device)[None] < length[:, None]
        allowed = self._allowed(x.shape[1], x.device, chunk, window)
        layer_offset = 0
        for ds, qdim, stack in zip(
            self.downsampling_factor, self.qdims, self.encoder.encoders
        ):
            if ds > 1:
                x = x * valid.unsqueeze(-1)
            x = x.reshape(x.shape[0], -1, x.shape[-1] * ds)
            table = self.encoder.rope_bank.tables[RoPETable.key(qdim, self.max_seq_len)]
            cos, sin = table(torch.arange(x.shape[1], device=x.device))
            hook = (
                (
                    lambda value, index: self.language_film(
                        value, layer_offset + index, lang_embedding
                    )
                )
                if self.language_film is not None
                else None
            )
            x = stack(
                x,
                cos,
                sin,
                valid[:, ::ds],
                allowed[::ds, ::ds],
                hook,
                chunk // ds if chunk > 0 else chunk,
            )
            layer_offset += len(stack.layers)
            x = x.reshape(x.shape[0], -1, x.shape[-1] // ds)
        return (self.encoder.out_norm(x[:, :original]).transpose(1, 2), length)

    def _create_layer_states(self) -> List[LayerStreamState]:
        return [
            ZapformerLayerStreamState(has_convolution=layer.conv_module is not None)
            for stack in self.encoder.encoders
            for layer in stack.layers
        ]

    def _stream_geometry(
        self,
        attn,
        x,
        valid,
        position,
        cache_valid,
        chunk_size,
        ds,
        n_past,
        history_frames,
    ):
        qpos = position + torch.arange(x.shape[1], device=x.device)[None, :, None] * ds
        kpos = (
            position
            - n_past * ds
            + torch.arange(history_frames, device=x.device)[None] * ds
        )
        window = (
            None
            if self.dual_mode and isinstance(chunk_size, Tensor)
            else self._context_modes[chunk_size] if self.dual_mode else self.window_size
        )
        allowed = self._attention_mask(qpos, kpos, chunk_size, window)
        past_valid = (
            torch.ones(1, n_past, device=x.device, dtype=torch.bool)
            if cache_valid is None
            else torch.arange(n_past, device=x.device)[None]
            >= n_past
            - torch.as_tensor(cache_valid, device=x.device).reshape(-1, 1) // ds
        )
        key_valid = torch.cat((past_valid.expand(x.shape[0], -1), valid), dim=1)
        context = allowed & key_valid[:, None]
        table = self.encoder.rope_bank.tables[
            RoPETable.key(attn.qdim, self.max_seq_len)
        ]
        positions = torch.arange(history_frames, device=x.device)[None]
        if cache_valid is not None:
            positions = (
                positions
                - n_past
                + torch.as_tensor(cache_valid, device=x.device).reshape(-1, 1) // ds
            ).clamp_min(0)
        cos, sin = (value[0, 0][positions][:, None] for value in (table.cos, table.sin))
        return (context, cos, sin)

    def _stream_layer(self, layer, x, cache, state, ds, valid, geometry=None):
        chunk_size, position = (state.chunk_size, state.position)
        cache_len, cache_valid = (state.left_context // ds, state.valid)
        batched = isinstance(position, Tensor) and position.ndim == 1
        position = torch.as_tensor(position, device=x.device).reshape(-1, 1, 1)
        original, qk = (x, x)
        x = x + layer.feed_forward1(x)
        history_q = qk if cache.query is None else torch.cat((cache.query, qk), dim=1)
        history_v = x if cache.value is None else torch.cat((cache.value, x), dim=1)
        n_past = history_q.shape[1] - x.shape[1]
        attn = layer.self_attn
        key = (ds, n_past, attn.qdim)
        if geometry is None or key not in geometry:
            masks = self._stream_geometry(
                attn,
                x,
                valid,
                position,
                cache_valid,
                chunk_size,
                ds,
                n_past,
                history_q.shape[1],
            )
            if geometry is not None:
                geometry[key] = masks
        else:
            masks = geometry[key]
        context, cos, sin = masks
        x = x + attn(history_q, history_v, cos, sin, ~context, offset=n_past)
        cache.query = history_q[:, -cache_len:] if cache_len else history_q[:, :0]
        cache.value = history_v[:, -cache_len:] if cache_len else history_v[:, :0]
        if batched:
            lengths = valid.sum(1)
            cache.query, cache.value = (
                _stream_tail(history.transpose(1, 2), lengths, cache_len).transpose(
                    1, 2
                )
                for history in (history_q, history_v)
            )
        if layer.conv_module is not None:
            x = x + layer.conv_module(
                x,
                valid,
                context,
                cache,
                cache_len,
                chunk_size // ds,
                position.reshape(-1) // ds,
                batched,
            )
        if layer.feed_forward2 is not None:
            x = x + layer.feed_forward2(x)
        return layer.norm(original + 0.25 * (x - original))

    def _prepare_export_features(self, features):
        multiple = max(self.downsampling_factor)
        padding = features.new_zeros(
            features.shape[0], -features.shape[1] % multiple, features.shape[2]
        )
        return torch.cat((features, padding), dim=1)

    def _forward_chunk(self, x, encoded_len, state, lang_embedding=None):
        valid_full = (
            torch.arange(x.shape[1], device=x.device)[None] < encoded_len[:, None]
        )
        geometry = {} if x.is_cuda and (not torch.onnx.is_in_onnx_export()) else None
        idx = 0
        for ds, stack in zip(self.downsampling_factor, self.encoder.encoders):
            if ds > 1:
                x = x * valid_full.unsqueeze(-1)
            x = x.reshape(x.shape[0], -1, x.shape[-1] * ds)
            original = x
            x = stack.proj(x)
            bypass = stack.residual_scales[0] * x
            x = stack.input_scale * x
            for i, layer in enumerate(stack.layers):
                x = self._stream_layer(
                    layer,
                    x,
                    state.layers[idx],
                    state,
                    ds,
                    valid_full[:, ::ds],
                    geometry,
                )
                if self.language_film is not None:
                    x = self.language_film(x, idx, lang_embedding)
                bypass = bypass + stack.residual_scales[i + 1] * x
                idx += 1
            x = original + stack.proj(bypass, transpose=True)
            x = x.reshape(x.shape[0], -1, x.shape[-1] // ds)
        return self.encoder.out_norm(x)

    @property
    def frontend(self):
        return self.encoder_embed


LONGFORM_THRESHOLD = 30 * SAMPLE_RATE


class GigaAM(nn.Module):
    """
    Giga Acoustic Model: Self-Supervised Model for Speech Tasks
    """

    def __init__(self, cfg: omegaconf.DictConfig):
        super().__init__()
        self.cfg = cfg
        self.language_fusion: Optional[nn.Module] = None
        self.preprocessor = _instantiate(self.cfg.preprocessor)
        self.encoder = _instantiate(self.cfg.encoder)
        self.encoder.frame_shift_ms = (
            1000
            * self.preprocessor.hop_length
            * self.encoder.subsampling_factor
            / self.cfg.preprocessor.sample_rate
        )

    def forward(
        self,
        features: Tensor,
        feature_lengths: Tensor,
        language=None,
        *,
        future_context_ms=None,
    ):
        """
        Perform forward pass through the preprocessor and encoder.
        """
        embedding = self.encode_language(language, features.shape[0])
        features, feature_lengths = self.preprocessor(features, feature_lengths)
        kwargs = {"lang_embedding": embedding} if embedding is not None else {}
        if future_context_ms:
            context = {
                int(c.future_context_ms): c for c in self.cfg.streaming.contexts
            }[future_context_ms]
            frame_ms = self.encoder.frame_shift_ms
            kwargs.update(
                chunk_size=int(future_context_ms / frame_ms),
                left_context=int(context.left_context),
            )
        encoder_dtype = next(self.encoder.parameters()).dtype
        with torch.autocast(
            device_type=self._device.type,
            dtype=encoder_dtype,
            enabled=self._device.type == "cuda" and encoder_dtype != torch.float32,
        ):
            encoded, lengths = self.encoder(features, feature_lengths, **kwargs)
        if self.language_fusion is not None:
            encoded = self.language_fusion(encoded, embedding)
        return (encoded, lengths)

    def encode_language(self, language, batch_size):
        return None

    @property
    def _device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def _dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def prepare_wav(
        self, wav_file: str, max_samples: Optional[int] = None
    ) -> Tuple[Tensor, Tensor]:
        """
        Prepare audio on the model device, optionally rejecting overlong input first.
        """
        wav = load_audio(wav_file)
        if max_samples is not None and wav.numel() > max_samples:
            raise ValueError("Audio exceeds 30 seconds. Use transcribe_longform(...).")
        wav = wav.to(device=self._device, dtype=torch.float32).unsqueeze(0)
        length = torch.full([1], wav.shape[-1], device=self._device)
        return (wav, length)

    def embed_audio(self, wav_file: str) -> Tuple[Tensor, Tensor]:
        """
        Extract audio representations using the GigaAM model.
        """
        wav, length = self.prepare_wav(wav_file)
        encoded, encoded_len = self.forward(wav, length)
        return (encoded, encoded_len)

    def to_onnx(
        self,
        dir_path=".",
        dtype=torch.float32,
        future_context_ms=None,
        streaming=False,
        dynamic_context=None,
    ):
        """
        Export onnx model encoder to the specified dir.
        """
        return export_onnx(
            self, dir_path, dtype, future_context_ms, streaming, dynamic_context
        )

    def _to_onnx(
        self, dir_path: str = ".", dtype: Optional[torch.dtype] = torch.float32
    ) -> None:
        """
        Export onnx model encoder to the specified dir.
        """
        encoder = self.encoder
        module = self if encoder.export_head or hasattr(self, "heads") else encoder
        saved_forward = module.forward
        setattr(module, "forward", module.forward_for_export)
        name = self.cfg.model_name
        try:
            with encoder.onnx_export_mode():
                onnx_converter(
                    name if encoder.export_head else f"{name}_encoder",
                    module,
                    dir_path,
                    inputs=(
                        encoder.input_example(batch_size=2, seqlen=96)
                        if hasattr(self, "heads")
                        else encoder.input_example()
                    ),
                    input_names=encoder.input_names(),
                    output_names=encoder.output_names(),
                    dynamic_axes=encoder.dynamic_axes(),
                    export_dtype=dtype,
                )
        finally:
            setattr(module, "forward", saved_forward)

    def _decode_head(
        self,
        head,
        decoding,
        encoded,
        encoded_lengths,
        wav_lengths=None,
        word_timestamps=False,
    ):
        parameter = next(head.parameters(), None)
        if parameter is not None:
            encoded = encoded.to(parameter.dtype)
        decoded = decoding.decode(head, encoded, encoded_lengths)
        if not word_timestamps:
            return [(text, None) for (text, _, _) in decoded]
        return [
            (
                text,
                frames_to_words(
                    decoding.tokenizer,
                    tokens,
                    frames,
                    compute_frame_shift(int(wav_lengths[i]), int(encoded_lengths[i])),
                ),
            )
            for (i, (text, tokens, frames)) in enumerate(decoded)
        ]


class GigaAMDualASR(GigaAM):

    def __init__(self, cfg: omegaconf.DictConfig):
        super().__init__(cfg)
        self.heads = nn.ModuleDict(
            {name: _instantiate(cfg.heads[name]) for name in ("e2e", "raw")}
        )
        self.language_embedding = self.language_fusion = None
        self.default_language = None
        self._initialize_language_conditioning(cfg)
        self.decodings = {
            name: _instantiate(cfg.decodings[name]) for name in self.heads
        }

    def _initialize_language_conditioning(self, cfg):
        conditioning = cfg.get("language_conditioning")
        if conditioning and (
            conditioning.get("film", {}).get("enabled", False)
            or conditioning.get("late_fusion", {}).get("enabled", False)
        ):
            self.language_embedding = LanguageEmbedding(conditioning)
            if conditioning.get("film", {}).get("enabled", False):
                self.encoder.language_film = LanguageFiLM(
                    self.encoder.layer_dims,
                    conditioning["embedding_dim"],
                    conditioning["film"],
                )
            if conditioning.get("late_fusion", {}).get("enabled", False):
                self.language_fusion = LanguageLateFusion(
                    cfg.heads.raw.joint.enc_hidden,
                    conditioning["embedding_dim"],
                    conditioning["late_fusion"],
                )

    def forward_for_export(self, features, lengths, *values):
        embedding = None
        if self.language_embedding is not None:
            values = list(values)
            context = self.encoder._onnx_context
            index = (
                2 + int(context[2])
                if isinstance(context, tuple)
                else int(isinstance(context, dict))
            )
            vector = values.pop(index)
            embedding = self.language_embedding.forward_for_export(vector)
        with torch.autocast(
            device_type=features.device.type,
            dtype=torch.float16,
            enabled=features.is_cuda and self._dtype == torch.float16,
        ):
            encoded, *outputs = self.encoder.forward_for_export(
                features, lengths, *values, lang_embedding=embedding
            )
        if self.language_fusion is not None:
            encoded = self.language_fusion(encoded, embedding)
        return (encoded.float(), *outputs)

    def _to_onnx(
        self,
        dir_path=".",
        dtype=torch.float32,
        future_context_ms=None,
        streaming=False,
        dynamic_context=None,
    ):
        if dynamic_context is None:
            dynamic_context = streaming
        self.encoder._onnx_context = future_context_ms
        self.encoder.export_language_dim = (
            self.language_embedding.weight.shape[0]
            if self.language_embedding is not None
            else 0
        )
        if streaming:
            return _export_streaming(self, dir_path, future_context_ms, dynamic_context)
        if future_context_ms is None:
            graph = DualASRExport(self)
            example = self.encoder.input_example(batch_size=2, seqlen=96)
            onnx_converter(
                f"{self.cfg.model_name}_encoder",
                graph,
                dir_path,
                example,
                self.encoder.input_names(),
                graph.output_names,
                graph.dynamic_axes(),
                export_dtype=None,
            )
            if not graph.ctc:
                _export_advance(
                    self, dir_path, f"{self.cfg.model_name}_advance", example[0]
                )
            self.cfg.onnx_fc = list(self.heads)
            _save_onnx_config(self, dir_path)
            return
        super()._to_onnx(dir_path, None)
        _export_heads(self, dir_path)
        _save_onnx_config(self, dir_path, future_context_ms)

    def encode_language(self, language, batch_size):
        if self.language_embedding is None:
            return None
        language = self.default_language if language is None else language
        return self.language_embedding(language, batch_size)

    @torch.inference_mode()
    def decode(self, encoded: Tensor, lengths: Tensor) -> Dict[str, List[str]]:
        return {
            name: [text for (text, _) in items]
            for (name, items) in self._decode(encoded, lengths, None).items()
        }

    def _decode(self, encoded, encoded_lengths, wav_lengths, word_timestamps=False):
        return {
            name: self._decode_head(
                head,
                self.decodings[name],
                encoded,
                encoded_lengths,
                wav_lengths,
                word_timestamps,
            )
            for (name, head) in self.heads.items()
        }

    @torch.inference_mode()
    def transcribe(
        self,
        wav_file: str,
        word_timestamps: bool = False,
        *,
        language=None,
        future_context_ms=None,
    ) -> Dict[str, TranscriptionResult]:
        """Transcribe one file independently for each head, optionally with words."""
        wav, lengths = self.prepare_wav(wav_file, max_samples=LONGFORM_THRESHOLD)
        encoded, encoded_lengths = self.forward(
            wav, lengths, language, future_context_ms=future_context_ms
        )
        return {
            name: TranscriptionResult(text=items[0][0], words=items[0][1])
            for (name, items) in self._decode(
                encoded, encoded_lengths, lengths, word_timestamps
            ).items()
        }


MAX_LETTERS_PER_FRAME = 3


def _session_float_dtype(session: Any, name=None) -> np.dtype:
    """Infer numpy float dtype from a named or first float input of an ONNX session."""
    _type_map: Dict[str, np.dtype] = {
        "tensor(float16)": np.dtype(np.float16),
        "tensor(float)": np.dtype(np.float32),
        "tensor(double)": np.dtype(np.float64),
    }
    for inp in [*session.get_inputs(), *session.get_outputs()]:
        if name is not None and inp.name != name:
            continue
        if inp.type in _type_map:
            return _type_map[inp.type]
    return np.dtype(np.float32)


def _build_inputs(session: Any, values: List[np.ndarray]) -> dict:
    return {node.name: data for (node, data) in zip(session.get_inputs(), values)}


def infer_onnx(
    data: Union[str, Sequence[Union[str, np.ndarray, torch.Tensor]]],
    model_cfg: omegaconf.DictConfig,
    sessions: Any,
    preprocessor: Optional[FeatureExtractor] = None,
    tokenizer: Optional[Tokenizer] = None,
    batch_size: int = 16,
    num_workers: int = 0,
    progress: bool = True,
    language=None,
    *,
    streaming=None,
    future_context_ms=None,
    vad=None,
) -> Union[List[str], np.ndarray, List[np.ndarray], Dict[str, List[str]]]:
    """Infer SSL/ASR, optionally segmenting long audio with VAD ONNX sessions."""
    if model_cfg.model_name == "vad":
        preprocessor = preprocessor or _instantiate(model_cfg.preprocessor)
        samples = AudioDataset(
            cast(
                List[Union[str, np.ndarray, torch.Tensor]],
                (
                    [data]
                    if isinstance(data, str) and Path(data).suffix != ".tsv"
                    else data
                ),
            )
        )
        session = sessions[0]
        dtype = _session_float_dtype(session)
        feature_dtype = torch.from_numpy(np.empty((), dtype)).dtype

        def forward(features, lengths):
            inputs = [features.to(feature_dtype), lengths.cpu().numpy()]
            return torch.from_numpy(_run(session, inputs)[0])

        return [
            speech_probabilities(
                samples[i], preprocessor, forward, batch_size, model_cfg
            ).numpy()
            for i in range(len(samples))
        ]
    if vad is not None:
        paths = [data] if isinstance(data, str) else data
        longform_texts: Dict[str, List[str]] = {
            name: [] for name in (model_cfg.heads if model_cfg.get("heads") else [""])
        }
        for index, path in enumerate(paths):
            if not isinstance(path, str) or Path(path).suffix == ".tsv":
                raise ValueError("Long-form ONNX inference requires audio paths")
            segments, _ = _segment_audio_file(
                path,
                16000,
                vad=lambda audio: cast(
                    List[np.ndarray],
                    infer_onnx([audio], vad[1], vad[0], batch_size=batch_size),
                )[0],
            )
            longform_decoded = (
                cast(
                    Union[List[str], Dict[str, List[str]]],
                    infer_onnx(
                        segments,
                        model_cfg,
                        sessions,
                        preprocessor,
                        tokenizer,
                        batch_size,
                        num_workers,
                        progress,
                        (
                            language[index]
                            if isinstance(language, (list, tuple))
                            else language
                        ),
                        streaming=streaming,
                        future_context_ms=future_context_ms,
                    ),
                )
                if segments
                else {name: [] for name in longform_texts}
            )
            batches = (
                longform_decoded
                if isinstance(longform_decoded, dict)
                else {"": longform_decoded}
            )
            for name, chunk_texts in batches.items():
                longform_texts[name].append(" ".join(chunk_texts))
        return longform_texts if model_cfg.get("heads") else longform_texts[""]
    manifest = sessions.get("manifest") if isinstance(sessions, dict) else None
    if manifest and "whole" not in sessions:
        raise ValueError(
            "Re-export streaming artifacts with the batched whole-audio graph"
        )
    model_name = model_cfg.model_name
    if any((s in model_name for s in ["v1", "v2", "emo"])) and batch_size > 32:
        logging.warning(
            f"Batch size {batch_size} can be too large for v1/v2-family models. "
            "This value can cause CUDA/cuDNN errors in Conv2d subsampling. "
            "Forcing batch size to 32."
        )
        batch_size = 32
    if preprocessor is None:
        preprocessor = _instantiate(model_cfg.preprocessor)
        encoder = (
            (sessions["whole"] if "whole" in sessions else sessions["encoder"])
            if isinstance(sessions, dict)
            else sessions[0]
        )
        device = getattr(encoder, "cuda_device", None)
        if device is None and hasattr(encoder, "get_provider_options"):
            options = encoder.get_provider_options().get("CUDAExecutionProvider")
            if options:
                device = torch.device("cuda", int(options["device_id"]))
        if device is not None:
            preprocessor.to(device)
    dual = bool(model_cfg.get("heads"))
    if isinstance(data, str) and Path(data).suffix != ".tsv":
        data = [data]
    dataset = AudioDataset(cast(List[Union[str, np.ndarray, torch.Tensor]], data))
    loader = (
        [AudioDataset.collate(list(dataset))]
        if not num_workers and 0 < len(dataset) <= batch_size
        else torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            collate_fn=AudioDataset.collate,
            num_workers=num_workers,
        )
    )
    enc_sess = (
        (sessions["whole"] if "whole" in sessions else sessions["encoder"])
        if isinstance(sessions, dict)
        else sessions[0]
    )
    dtype = _session_float_dtype(enc_sess)
    device = (
        next(preprocessor.buffers(), torch.empty(0)).device
        if isinstance(preprocessor, nn.Module)
        else torch.device("cpu")
    )
    feature_dtype = torch.from_numpy(np.empty((), dtype)).dtype
    representations = "ssl" in model_name
    label_decodings = sessions.get("fc", {}) if isinstance(sessions, dict) else {}
    advance = sessions.get("advance") if isinstance(sessions, dict) else None
    packet_decoder = sessions.get("packet_decode") if manifest else None
    outputs = []
    model = None
    if not (representations or label_decodings):
        if isinstance(sessions, dict) and tokenizer is None:
            model = sessions.get("whole_model")
        if model is None:
            model = _Model(model_cfg, sessions, tokenizer=tokenizer)
    texts: Dict[str, List[str]] = {
        name: [] for name in (model.heads if model else label_decodings)
    }
    conditioning = model.language if model else None
    if label_decodings and any(
        (node.name == "language_vector" for node in enc_sess.get_inputs())
    ):
        conditioning = LanguageEmbedding(model_cfg.language_conditioning)
    language = model_cfg.get("onnx_default_language") if language is None else language
    offset = 0
    for wavs, wav_lens in tqdm(loader, desc="ASR inference", disable=not progress):
        features, lengths = preprocessor(
            wavs.to(device=device, dtype=torch.float32), wav_lens
        )
        features = features.to(feature_dtype)
        values = [features, lengths.cpu().numpy().astype(np.int64, copy=False)]
        if manifest:
            context_ms = (
                manifest["future_context_ms"]
                if future_context_ms is None
                else future_context_ms
            )
            if streaming is False or not context_ms:
                chunk = -1
            else:
                allowed = {
                    int(c.future_context_ms) for c in model_cfg.streaming.contexts
                }
                if context_ms not in allowed:
                    raise ValueError(f"Unsupported future context: {context_ms}")
                chunk = int(context_ms / manifest["frame_shift_ms"])
            values.append(np.array([chunk], dtype=np.int64))
        if conditioning is not None:
            tags = (
                language[offset : offset + len(wavs)]
                if isinstance(language, (list, tuple))
                else language
            )
            values.append(
                conditioning.encode_tags(tags, len(wavs))
                .numpy()
                .astype(_session_float_dtype(enc_sess, "language_vector"), copy=False)
            )
        encoded_outputs = _run(enc_sess, values)
        offset += len(wavs)
        if label_decodings:
            lengths, labels = encoded_outputs
            if advance is not None:
                (tokens,) = _run(advance, [labels, lengths])
                for name, rows in zip(model_cfg.onnx_fc, tokens.transpose(1, 2, 0)):
                    texts[name].extend(
                        (
                            label_decodings[name].tokenizer.decode(
                                row[row >= 0].tolist()
                            )
                            for row in rows
                        )
                    )
            else:
                lengths = torch.from_numpy(lengths)
                for name, values in zip(model_cfg.onnx_fc, labels):
                    decoded = label_decodings[name].decode_labels(
                        torch.from_numpy(values), lengths
                    )
                    texts[name].extend((row[0] for row in decoded))
            continue
        if model is None:
            outputs.extend(list(encoded_outputs[0]))
            continue
        encoded, lengths = encoded_outputs
        if packet_decoder is not None and manifest is not None:
            names = manifest["packet_heads"]
            previous = np.repeat(
                [[model.decodings[name].blank_id] for name in names], len(wavs), axis=1
            )
            width = model_cfg.heads[names[0]].decoder.pred_hidden
            state = np.zeros((*previous.shape, width), dtype=np.float32)
            tokens, *_ = _run(
                packet_decoder, [encoded, lengths, previous, state, state]
            )
            for name, rows in zip(names, tokens.transpose(1, 2, 0)):
                texts[name].extend(
                    (
                        model.decodings[name].tokenizer.decode(row[row >= 0].tolist())
                        for row in rows
                    )
                )
            continue
        for name, decoding in model.decodings.items():
            decoded = decoding.decode(
                model.heads[name], torch.from_numpy(encoded), torch.from_numpy(lengths)
            )
            texts[name].extend((value[0] for value in decoded))
    return outputs if representations else texts if dual else texts["head"]


def _providers_list(
    provider: Optional[str], *, use_tf32=True
) -> List[Union[str, Tuple[str, dict]]]:
    try:
        import onnxruntime as rt
    except ImportError as error:
        raise ImportError("Install onnxruntime for ONNX inference") from error
    if provider == "CPUExecutionProvider":
        return ["CPUExecutionProvider"]
    if provider is not None and provider != "CUDAExecutionProvider":
        if provider not in rt.get_available_providers():
            raise RuntimeError(
                f"Required ONNX Runtime provider unavailable: {provider}"
            )
        return [provider]
    cuda_opts = {"cudnn_conv_algo_search": "HEURISTIC"}
    if not use_tf32:
        cuda_opts["use_tf32"] = "0"
    if "CUDAExecutionProvider" in rt.get_available_providers():
        return [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def load_onnx(
    onnx_dir,
    model_version=None,
    provider=None,
    *,
    streaming=None,
    session_factory=None,
    num_threads=None,
):
    """
    Load standalone ASR or SSL ONNX sessions.
    CPU sessions use eight threads unless ``num_threads`` is set.
    """
    try:
        import onnxruntime as rt
    except ImportError as error:
        raise ImportError("Install onnxruntime for ONNX inference") from error
    directory = Path(onnx_dir)
    manifest_path = directory / f"{model_version}.streaming.json"
    if model_version is None:
        manifest_path = directory / "streaming.json"
    manifest = (
        json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    )
    if manifest is not None and model_version is None:
        model_version = manifest.get("model_name", model_version)
    cfg = omegaconf.OmegaConf.load(directory / f"{model_version}.yaml")
    if manifest is not None and provider is None:
        provider = "CPUExecutionProvider"
    raw_head = cfg.get("heads", {}).get("raw", {})
    streaming_ctc = manifest is not None and raw_head.get("_target_", "").endswith(
        ".CTCHead"
    )
    providers = (
        []
        if session_factory is not None
        else _providers_list(provider, use_tf32=not streaming_ctc)
    )
    options = rt.SessionOptions()
    options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = (
        num_threads
        if num_threads is not None
        else 8 if providers == ["CPUExecutionProvider"] else 2 if manifest else 1
    )
    options.inter_op_num_threads = 1
    options.log_severity_level = 3

    def create(filename, *, whole=False):
        path = directory / filename
        if session_factory is not None:
            return session_factory(path)
        session = rt.InferenceSession(
            str(path),
            providers=(
                _providers_list(provider) if whole and streaming_ctc else providers
            ),
            sess_options=options,
        )
        if provider is not None:
            session.disable_fallback()
        return session

    if cfg.get("heads") or manifest:
        heads, decodings = (cfg.heads, cfg.decodings)
        for config in decodings.values():
            if config.get("model_path"):
                config.model_path = str(directory / Path(config.model_path).name)
        if manifest is None and cfg.get("onnx_fc"):
            sessions = {
                "encoder": create(f"{model_version}_encoder.onnx"),
                "fc": _instantiate(decodings, _convert_="all"),
            }
            if heads[cfg.onnx_fc[0]].get("joint"):
                sessions["advance"] = create(f"{model_version}_advance.onnx")
            return (sessions, cfg)
        sessions = {
            "heads": {
                name: [
                    create(f"{model_version}{('_' + name if name else '')}_{part}.onnx")
                    for part in (
                        ("decoder", "joint") if head.get("joint") else ("ctc",)
                    )
                ]
                for (name, head) in heads.items()
            }
        }
        sessions["encoder"] = create(
            manifest["step"]["file"] if manifest else f"{model_version}_encoder.onnx"
        )
        if manifest:
            front = manifest["frontend"]
            sessions["frontend"] = create(front["file"])
            sessions["manifest"] = manifest
            if manifest.get("whole"):
                sessions["whole"] = create(
                    manifest["whole"]["file"], whole=bool(cfg.get("onnx_fc"))
                )
                if cfg.get("onnx_fc"):
                    sessions["fc"] = _instantiate(decodings, _convert_="all")
                    if heads[cfg.onnx_fc[0]].get("joint"):
                        filename = manifest.get("advance", {}).get(
                            "file", f"{model_version}_advance.onnx"
                        )
                        sessions["advance"] = create(filename)
                else:
                    sessions["whole_model"] = _Model(cfg, sessions)
            if "packet_decode" in manifest:
                sessions["packet_decode"] = create(manifest["packet_decode"])
        return (sessions, cfg)
    parts = (
        ("_encoder", "_decoder", "_joint")
        if "rnnt" in model_version
        else ("_encoder",) if "ssl" in model_version else ("",)
    )
    return ([create(f"{model_version}{part}.onnx") for part in parts], cfg)


def _run(session, values) -> List[np.ndarray]:
    if isinstance(values[0], torch.Tensor) and values[0].is_cuda:
        if getattr(session, "cuda_device", None) is not None:
            return session.run(None, _build_inputs(session, values))
        if (
            hasattr(session, "io_binding")
            and "CUDAExecutionProvider" in session.get_providers()
        ):
            return _run_cuda(session, values)
        values = [values[0].cpu(), *values[1:]]
    return session.run(
        None, _build_inputs(session, [np.ascontiguousarray(value) for value in values])
    )


def _run_cuda(session, values) -> List[np.ndarray]:
    features, *cpu_values = values
    features = features.contiguous()
    first, *inputs = session.get_inputs()
    binding = session.io_binding()
    binding.bind_input(
        first.name,
        "cuda",
        features.get_device(),
        _session_float_dtype(session),
        features.shape,
        features.data_ptr(),
    )
    for node, value in zip(inputs, cpu_values, strict=True):
        binding.bind_cpu_input(node.name, np.ascontiguousarray(value))
    for node in session.get_outputs():
        binding.bind_output(node.name)
    torch.cuda.current_stream(features.device).synchronize()
    session.run_with_iobinding(binding)
    return binding.copy_outputs_to_cpu()


def _zeros(spec):
    return [np.zeros(item["shape"], dtype=item["dtype"]) for item in spec]


def _run_cached_cuda(session, values, caches, device):
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    binding = session.io_binding()
    for node, value in zip(inputs, values):
        binding.bind_cpu_input(node.name, np.ascontiguousarray(value))
    packed = [
        torch.cat([torch.as_tensor(value, device=device) for value in parts])
        for parts in zip(*caches)
    ]
    retained = [
        torch.empty_like(
            cache, dtype=getattr(torch, _session_float_dtype(session, node.name).name)
        )
        for node, cache in zip(outputs[4:], packed, strict=True)
    ]

    def bind_caches(bind, nodes, tensors):
        for node, cache in zip(nodes, tensors, strict=True):
            bind(
                node.name,
                "cuda",
                device.index,
                _session_float_dtype(session, node.name),
                tuple(cache.shape),
                cache.data_ptr(),
            )

    bind_caches(binding.bind_input, inputs[len(values) :], packed)
    for node in outputs[:4]:
        binding.bind_output(node.name)
    bind_caches(binding.bind_output, outputs[4:], retained)
    torch.cuda.current_stream(device).synchronize()
    session.run_with_iobinding(binding)
    return [*(value.numpy() for value in binding.get_outputs()[:4]), *retained]


@dataclass
class _State(EncoderStreamState):
    valid: int = 0
    caches: Union[list, Tuple[list, int]] = field(default_factory=list)
    frontend: list = field(default_factory=list)


class _Encoder(nn.Module):

    def __init__(self, manifest, sessions, streaming=True):
        super().__init__()
        dtype = torch.from_numpy(
            np.empty((), _session_float_dtype(sessions["encoder"]))
        ).dtype
        self.anchor = nn.Parameter(torch.empty(0, dtype=dtype), requires_grad=False)
        self.manifest, self.sessions = (manifest, sessions)
        self.subsampling_factor = manifest["subsampling_factor"]
        self.frame_shift_ms = manifest["frame_shift_ms"]
        self.chunk_size = int(
            manifest["future_context_ms"] / manifest["frame_shift_ms"]
        )
        self.dynamic_context = any(
            (node.name == "context_frames" for node in sessions["encoder"].get_inputs())
        )
        self.streaming = streaming
        self.conditioned = any(
            (
                node.name == "language_vector"
                for node in sessions["encoder"].get_inputs()
            )
        )
        session = sessions["encoder"]
        self.cache_device = getattr(session, "cuda_device", None)
        if hasattr(session, "get_provider_options"):
            options = session.get_provider_options().get("CUDAExecutionProvider")
            if options:
                self.cache_device = torch.device("cuda", int(options["device_id"]))

    def create_stream_state(self, chunk, left):
        return _State()

    def forward(self, signal, lengths, state, final=False, lang_embedding=None):
        encoded, valid = self.forward_many([(signal, state, final, lang_embedding)])
        return (encoded[:, :, : valid[0]], lengths.new_tensor(valid), state)

    def forward_many(self, packets):
        manifest = self.manifest
        chunk = self.chunk_size
        size = self.subsampling_factor * chunk if self.streaming else None
        ready = [
            state.take_ready(signal, size, final, axis=2)
            for (signal, state, final, _) in packets
        ]
        rows = [i for (i, (_, count)) in enumerate(ready) if count]
        lengths = np.zeros(len(packets), dtype=np.int64)
        if not rows:
            return (torch.empty(len(packets), manifest["encoder_dim"], 0), lengths)
        states = [packets[i][1] for i in rows]
        counts = np.array([ready[i][1] for i in rows], dtype=np.int64)
        multiple = size or self.subsampling_factor
        physical = (int(counts.max()) + multiple - 1) // multiple * multiple
        mel = torch.cat([F.pad(ready[i][0], (0, physical - ready[i][1])) for i in rows])
        frontend_spec = manifest["frontend"]["states"]
        cache_spec = manifest["states"]
        if manifest.get("ctc_labels"):
            values, next_front = ([mel, counts], [])
            cache_spec = frontend_spec + cache_spec
        else:
            front = [state.frontend or _zeros(frontend_spec) for state in states]
            features, valid, *next_front = _run(
                self.sessions["frontend"],
                [mel, counts, *(np.concatenate(parts) for parts in zip(*front))],
            )
            values = [features, valid]
        if self.dynamic_context:
            values.append(np.array([chunk if self.streaming else -1], dtype=np.int64))
        values.extend(
            (
                np.array([getattr(s, key) for s in states], dtype=np.int64)
                for key in ("position", "valid")
            )
        )
        if self.conditioned:
            values.append(torch.cat([packets[i][3] for i in rows]))
        caches = [state.caches or _zeros(cache_spec) for state in states]
        session = self.sessions["encoder"]
        if hasattr(session, "run_cached"):
            result = session.run_cached(values, caches)
        elif self.cache_device is not None:
            result = _run_cached_cuda(session, values, caches, self.cache_device)
        else:
            result = _run(
                session, [*values, *(np.concatenate(parts) for parts in zip(*caches))]
            )
        encoded, valid, position, cache_valid, *next_caches = result
        output = np.zeros((len(packets), *encoded.shape[1:]), dtype=encoded.dtype)
        output[rows], lengths[rows] = (encoded, valid)
        for i, state in enumerate(states):
            state.frontend = [cache[i : i + 1].copy() for cache in next_front]
            if manifest.get("ctc_labels") and hasattr(session, "run_cached"):
                state.caches = (next_caches, i)
            else:
                state.caches = [
                    (
                        cache[i : i + 1].to(dtype=getattr(torch, spec["dtype"])).clone()
                        if self.cache_device is not None
                        else cache[i : i + 1].astype(spec["dtype"], copy=True)
                    )
                    for cache, spec in zip(next_caches, cache_spec, strict=True)
                ]
            state.position, state.valid = (int(position[i]), int(cache_valid[i]))
        return (torch.from_numpy(output), lengths)


class _CTC(CTCHead):

    def __init__(self, session, label_index=None):
        nn.Module.__init__(self)
        self.session = session
        self.label_index = label_index

    def forward(self, encoder_output):
        if self.label_index is not None:
            return encoder_output[:, self.label_index]
        return (
            encoder_output
            if self.session is None
            else torch.from_numpy(_run(self.session, [encoder_output])[0])
        )


class _Predictor(nn.Module):

    def __init__(self, session, cfg, blank):
        super().__init__()
        self.session, self.cfg, self.blank_id = (session, cfg, blank)

    def predict(self, label, state=None, batch_size=1):
        if label is None:
            label = torch.full((batch_size, 1), self.blank_id, dtype=torch.long)
        if state is None:
            shape = (
                self.cfg.decoder.pred_rnn_layers,
                batch_size,
                self.cfg.decoder.pred_hidden,
            )
            state = [
                np.zeros(shape, dtype=_session_float_dtype(self.session))
                for _ in range(2)
            ]
        decoded, h, c = _run(self.session, [label, *state])
        return (torch.from_numpy(decoded), (torch.from_numpy(h), torch.from_numpy(c)))


class _Joint(nn.Module):

    def __init__(self, session):
        super().__init__()
        self.session = session
        shape = getattr(session.get_inputs()[0], "shape", None)
        self.supports_frame_windows = shape is not None and (
            not isinstance(shape[2], int)
        )

    def joint(self, encoded, prediction):
        return torch.from_numpy(
            _run(self.session, [encoded.transpose(1, 2), prediction.transpose(1, 2)])[0]
        )


class _RNNT(RNNTHead):

    def __init__(self, sessions, cfg, blank):
        nn.Module.__init__(self)
        self.decoder = _Predictor(sessions[0], cfg, blank)
        self.joint = _Joint(sessions[1])


class _Model(nn.Module):

    def __init__(self, cfg, sessions, streaming=True, tokenizer=None):
        super().__init__()
        self.cfg = cfg
        dual = bool(cfg.get("heads"))
        encoder = sessions["encoder"] if isinstance(sessions, dict) else sessions[0]
        if isinstance(sessions, dict) and "manifest" in sessions:
            self.encoder = _Encoder(sessions["manifest"], sessions, streaming)
            self.preprocessor = _instantiate(cfg.preprocessor)
        self.language_fusion = None
        self.language = (
            LanguageEmbedding(cfg.language_conditioning)
            if any((node.name == "language_vector" for node in encoder.get_inputs()))
            else None
        )
        self._device = torch.device("cpu")
        heads = cfg.heads if dual else {"head": cfg.get("head")}
        decodings = cfg.decodings if dual else {"head": cfg.decoding}
        self.decodings = {
            name: (
                _instantiate(config, model_path=None)
                if not dual and tokenizer is not None
                else _instantiate(config)
            )
            for (name, config) in decodings.items()
        }
        self.heads = nn.ModuleDict()
        for name, config in heads.items():
            decoding = self.decodings[name]
            if not dual and tokenizer is not None:
                decoding.tokenizer = tokenizer
                decoding.blank_id = len(tokenizer)
            parts = sessions["heads"][name] if dual else sessions[1:]
            if config and config.get("joint"):
                if not dual:
                    decoding.max_symbols = MAX_LETTERS_PER_FRAME
                self.heads[name] = _RNNT(parts, config, decoding.blank_id)
            else:
                label_heads = (
                    sessions.get("manifest", {}).get("ctc_labels", ()) if dual else ()
                )
                index = label_heads.index(name) if label_heads else None
                self.heads[name] = _CTC(parts[0] if dual else None, index)

    def encode_language(self, language, batch_size):
        return (
            self.language.encode_tags(language, batch_size)
            if self.language is not None
            else None
        )


class OnnxGigaAMStreaming(GigaAMStreaming):

    def __init__(
        self,
        cfg,
        sessions,
        language=None,
        future_context_ms=None,
        *,
        streaming=True,
        word_timestamps=False,
        _model=None,
    ):
        nn.Module.__init__(self)
        inputs = {node.name for node in sessions["encoder"].get_inputs()}
        context = sessions["manifest"]["future_context_ms"]
        if "context_frames" not in inputs and (
            not streaming or future_context_ms not in (None, context)
        ):
            raise ValueError(
                "Fixed-context ONNX streaming supports only its exported context."
            )
        self._streaming = streaming
        super().__init__(
            _model if _model is not None else _Model(cfg, sessions, streaming),
            (
                sessions["manifest"]["future_context_ms"]
                if future_context_ms is None
                else future_context_ms
            ),
            cfg.get("onnx_default_language") if language is None else language,
            word_timestamps,
        )

    @property
    def streaming(self):
        return self._streaming

    def _configure_context(self, value):
        encoder = self.model.encoder
        if (
            not encoder.dynamic_context
            and value != encoder.manifest["future_context_ms"]
        ):
            raise ValueError(
                "Fixed-context ONNX streaming supports only its exported context."
            )
        super()._configure_context(value)

    @property
    def future_context_ms(self):
        return super().future_context_ms if self.streaming else None


class AudioDataset(torch.utils.data.Dataset):
    """
    Helper class for creating batched inputs
    """

    def __init__(self, lst: List[Union[str, np.ndarray, torch.Tensor]]):
        assert isinstance(
            lst[0], (str, np.ndarray, torch.Tensor)
        ), f"Unexpected dtype: {type(lst[0])}"
        self.lst = lst

    def __len__(self):
        return len(self.lst)

    def __getitem__(self, idx):
        return self._load_audio(self.lst[idx])

    @staticmethod
    def _load_audio(item: Union[str, np.ndarray, Tensor]) -> Tensor:
        if isinstance(item, str):
            try:
                with sf.SoundFile(item) as audio:
                    if audio.subtype == "PCM_16" and audio.channels == 1:
                        if audio.format == "WAV" and audio.samplerate == SAMPLE_RATE:
                            return torch.from_numpy(audio.read(dtype="float32"))
            except RuntimeError:
                pass
            return load_audio(item)
        if isinstance(item, np.ndarray):
            return torch.from_numpy(item)
        if isinstance(item, torch.Tensor):
            return item
        raise TypeError(f"Unexpected sample type: {type(item)}")

    @staticmethod
    def collate(wavs):
        lengths = torch.tensor([len(wav) for wav in wavs])
        max_len = lengths.max().item()
        wav_tns = torch.zeros(len(wavs), max_len, dtype=wavs[0].dtype)
        for idx, wav in enumerate(wavs):
            wav_tns[idx, : wav.shape[-1]] = wav.squeeze()
        return (wav_tns, lengths)


def _instantiate(config, **overrides):
    """Resolve saved GigaAM targets locally, without installing the source package."""
    value = omegaconf.OmegaConf.to_container(config, resolve=True)
    overrides.pop("_convert_", None)
    value.update(overrides)

    def create(item):
        if isinstance(item, list):
            return [create(value) for value in item]
        if not isinstance(item, dict):
            return item
        target = item.get("_target_")
        values = {
            key: create(value) for (key, value) in item.items() if key != "_target_"
        }
        return globals()[target.rsplit(".", 1)[-1]](**values) if target else values

    return create(value)


class GigaAMConfig(PretrainedConfig):
    model_type = "gigaam"

    def __init__(self, cfg=None, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg


class GigaAMModel(PreTrainedModel):
    config_class = GigaAMConfig
    base_model_prefix = "model"
    main_input_name = "features"
    _supports_assign_param_buffer = False

    def __init__(self, config):
        super().__init__(config)
        cfg = omegaconf.OmegaConf.create(config.cfg)
        for decoding in cfg.get("decodings", {}).values():
            if decoding.get("model_path"):
                decoding.model_path = getattr(config, "_tokenizer_paths", {}).get(
                    Path(decoding.model_path).name
                ) or cached_file(
                    config.name_or_path,
                    Path(decoding.model_path).name,
                    revision=getattr(config, "_commit_hash", None),
                    local_files_only=getattr(config, "local_files_only", False),
                )
        self.model = GigaAMDualASR(cfg) if cfg.get("heads") else GigaAM(cfg)
        object.__setattr__(self, "_stream", None)
        if hasattr(config, "_tokenizer_paths"):
            delattr(config, "_tokenizer_paths")

    def forward(
        self, features, feature_lengths, *, future_context_ms=None, language=None
    ):
        return self.model(
            features,
            feature_lengths,
            language=language,
            future_context_ms=future_context_ms,
        )

    def embed_audio(self, wav_file):
        return self.model.embed_audio(wav_file)

    def transcribe(
        self, wav_file, word_timestamps=False, *, future_context_ms=None, language=None
    ):
        return self.model.transcribe(
            wav_file,
            word_timestamps,
            language=language,
            future_context_ms=future_context_ms,
        )

    def transcribe_longform(
        self,
        wav_file,
        word_timestamps=False,
        fr_batch_size=16,
        fr_num_workers=0,
        *,
        future_context_ms=None,
        language=None,
        merge_gap=0.7,
        pad=0.2,
        strict_limit_duration=30.0,
        vad_batch_size=32,
        vad=None,
        threshold=0.5,
        neg_threshold=0.35,
        min_speech_duration=0.1,
        min_silence_duration=0.1,
    ):
        """Transcribe long audio using VAD and batched ASR segments."""
        if not hasattr(self.model, "heads"):
            raise ValueError("SSL models expose embeddings, not longform ASR")
        if vad is None:
            vad = getattr(self, "_longform_vad", None)
            if vad is None:
                vad = _load_vad_from_assets(
                    *self._longform_vad_asset_paths, device=self.model._device
                )
                object.__setattr__(self, "_longform_vad", vad)
            elif next(vad.parameters()).device != self.model._device:
                vad.to(device=self.model._device, dtype=torch.float32)
        return _transcribe_longform(
            self.model,
            wav_file,
            word_timestamps,
            fr_batch_size,
            fr_num_workers,
            language,
            future_context_ms,
            merge_gap=merge_gap,
            pad=pad,
            strict_limit_duration=strict_limit_duration,
            vad_batch_size=vad_batch_size,
            vad=vad,
            threshold=threshold,
            neg_threshold=neg_threshold,
            min_speech_duration=min_speech_duration,
            min_silence_duration=min_silence_duration,
        )

    def decode(self, encoded, lengths):
        return self.model.decode(encoded, lengths)

    def create_stream(
        self, future_context_ms=None, *, word_timestamps=False, language=None
    ):
        """Create a stateful ASR stream that accepts arbitrary mono packets."""
        if not hasattr(self.model, "heads"):
            raise ValueError("SSL models expose embeddings, not ASR streams")
        return GigaAMStreaming(
            self.model,
            future_context_ms,
            language=language,
            word_timestamps=word_timestamps,
        )

    @property
    def future_context_ms(self):
        return self._stream.future_context_ms if self._stream is not None else None

    def set_future_context_ms(self, value):
        if self._stream is None:
            self.reset_state(value)
        else:
            self._stream.set_future_context_ms(value)

    def reset_state(
        self, future_context_ms=None, *, word_timestamps=None, language=None
    ):
        if language is not None:
            self.set_language(language)
        if self._stream is not None:
            if future_context_ms is None and word_timestamps is None:
                self._stream.reset_state()
                return self._stream
            if future_context_ms is None:
                future_context_ms = self._stream.future_context_ms
            if word_timestamps is None:
                word_timestamps = self._stream.word_timestamps
        object.__setattr__(
            self,
            "_stream",
            self.create_stream(
                future_context_ms,
                word_timestamps=bool(word_timestamps),
                language=language,
            ),
        )
        return self._stream

    def set_language(self, value):
        if not hasattr(self.model, "heads"):
            raise ValueError("SSL is not language-conditioned")
        self.model.default_language = value
        if self._stream is not None:
            self._stream.set_language(value)

    def transcribe_partial(self, audio, final=False):
        if self._stream is None:
            self.reset_state()
        return self._stream.transcribe_partial(audio, final=final)

    def flush(self):
        if self._stream is None:
            self.reset_state()
        return self._stream.flush()

    def to_onnx(
        self,
        dir_path=".",
        dtype=torch.float32,
        *,
        future_context_ms=None,
        streaming=False,
        dynamic_context=None,
    ):
        if streaming and (not hasattr(self.model, "heads")):
            raise ValueError("SSL models expose features, not streaming ASR export")
        return self.model.to_onnx(
            dir_path, dtype, future_context_ms, streaming, dynamic_context
        )

    @staticmethod
    def load_onnx(*args, **kwargs):
        return load_onnx(*args, **kwargs)

    @staticmethod
    def infer_onnx(*args, **kwargs):
        return infer_onnx(*args, **kwargs)

    @staticmethod
    def create_onnx_stream(
        cfg, sessions, future_context_ms=None, *, word_timestamps=False, language=None
    ):
        return OnnxGigaAMStreaming(
            cfg,
            sessions,
            language=language,
            future_context_ms=future_context_ms,
            word_timestamps=word_timestamps,
        )

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        language = kwargs.pop("language", None)
        fp16_encoder = kwargs.pop("fp16_encoder", False)
        requested_dtype = kwargs.get("dtype", kwargs.get("torch_dtype"))
        device = kwargs.pop("device", None)
        streaming = kwargs.pop("streaming", False)
        context = kwargs.pop("future_context_ms", None)
        words = kwargs.pop("word_timestamps", False)
        if requested_dtype in (torch.float16, torch.bfloat16):
            kwargs.pop("dtype", None)
            kwargs["torch_dtype"] = torch.float32
        config = kwargs.get("config")
        download = {
            key: kwargs[key]
            for key in (
                "token",
                "use_auth_token",
                "cache_dir",
                "revision",
                "local_files_only",
                "force_download",
                "subfolder",
                "proxies",
                "resume_download",
            )
            if key in kwargs
        }
        if config is None:
            config = cls.config_class.from_pretrained(
                pretrained_model_name_or_path, **download
            )
            kwargs["config"] = config
        commit = getattr(config, "_commit_hash", None)
        if commit:
            download["revision"] = commit
        config._tokenizer_paths = {
            Path(node["model_path"]).name: cached_file(
                pretrained_model_name_or_path, Path(node["model_path"]).name, **download
            )
            for node in config.cfg.get("decodings", {}).values()
            if node.get("model_path")
        }
        model = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        if hasattr(model.model, "heads"):
            model.model.default_language = language
            vad_asset_paths = (
                cached_file(
                    pretrained_model_name_or_path, "vad.safetensors", **download
                ),
                cached_file(
                    pretrained_model_name_or_path, "vad_config.json", **download
                ),
            )
            object.__setattr__(model, "_longform_vad_asset_paths", vad_asset_paths)
        if device is not None:
            model.to(device)
        target = next(model.parameters()).device
        if target.type == "cuda":
            encoder_dtype = (
                torch.float16
                if fp16_encoder
                else (
                    requested_dtype
                    if requested_dtype in (torch.float16, torch.bfloat16)
                    else torch.float32
                )
            )
            model.model.encoder.to(dtype=encoder_dtype)
            model.model.preprocessor.float()
            if hasattr(model.model, "heads"):
                model.model.heads.float()
            language_embedding = getattr(model.model, "language_embedding", None)
            if language_embedding is not None:
                language_embedding.float()
            language_fusion = getattr(model.model, "language_fusion", None)
            if language_fusion is not None:
                language_fusion.float()
        else:
            model.model.float()
            encoder_dtype = torch.float32
        model.model.cfg.encoder_autocast_dtype = str(encoder_dtype).removeprefix(
            "torch."
        )
        if streaming:
            model.reset_state(context, word_timestamps=words)
        return model


def _VADrtt_half(x: Tensor) -> Tensor:
    x1, x2 = (x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :])
    return torch.cat([-x2, x1], dim=x1.ndim - 1)


def _VADapply_rotary_pos_emb(
    q: Tensor, k: Tensor, cos: Tensor, sin: Tensor, offset: int = 0
) -> Tuple[Tensor, Tensor]:
    """
    Applies Rotary Position Embeddings to query and key tensors.
    """
    cos, sin = (
        cos[offset : q.shape[0] + offset, ...],
        sin[offset : q.shape[0] + offset, ...],
    )
    cos = cos.to(dtype=q.dtype)
    sin = sin.to(dtype=q.dtype)
    return (q * cos + _VADrtt_half(q) * sin, k * cos + _VADrtt_half(k) * sin)


class _VADStridingSubsampling(nn.Module):
    """
    Strided Subsampling layer used to reduce the sequence length.
    """

    def __init__(
        self,
        subsampling: str,
        kernel_size: int,
        subsampling_factor: int,
        feat_in: int,
        feat_out: int,
        conv_channels: int,
    ):
        super().__init__()
        self.subsampling_factor = subsampling_factor
        self.subsampling_type = subsampling
        assert self.subsampling_type in ["conv1d", "conv2d"]
        self._sampling_num = int(math.log(subsampling_factor, 2))
        self._stride = 2
        self._kernel_size = kernel_size
        self._padding = (self._kernel_size - 1) // 2
        layers: List[nn.Module] = []
        in_channels = 1 if self.subsampling_type == "conv2d" else feat_in
        subs_conv_class = (
            torch.nn.Conv2d if self.subsampling_type == "conv2d" else torch.nn.Conv1d
        )
        for _ in range(self._sampling_num):
            layers.append(
                subs_conv_class(
                    in_channels=in_channels,
                    out_channels=conv_channels,
                    kernel_size=self._kernel_size,
                    stride=self._stride,
                    padding=self._padding,
                )
            )
            layers.append(nn.ReLU())
            in_channels = conv_channels
        out_length = self.calc_output_length(torch.tensor(feat_in))
        if self.subsampling_type == "conv2d":
            self.out = torch.nn.Linear(conv_channels * int(out_length), feat_out)
        self.conv = torch.nn.Sequential(*layers)

    def calc_output_length(
        self, lengths: Tensor, num_stages: Optional[int] = None
    ) -> Tensor:
        """
        Valid length after applying ``num_stages`` strided subsampling conv
        stages (defaults to all of them, i.e. the full subsampling output).
        """
        if num_stages is None:
            num_stages = self._sampling_num
        add_pad = 2 * self._padding - self._kernel_size
        lengths = lengths.to(torch.float)
        for _ in range(num_stages):
            lengths = torch.floor((lengths + add_pad) / self._stride + 1.0)
        return lengths.to(dtype=torch.int)

    def _mask_time(self, x: Tensor, lengths: Tensor) -> Tensor:
        """
        Zero out the padded tail along the time axis (dim 2). The subsampling
        convolutions are strided and have a receptive field wider than the
        stride, so the padded frames of shorter samples leak into the last
        valid frames. Left unmasked, the padding is the log-mel floor
        (``log(1e-9) ~= -20.7``) of zero-padded audio, not zero, so a batched
        short sample sees a different boundary than the same sample run alone
        (where conv zero-padding applies instead). Re-zeroing after every conv
        stage keeps the valid frames of batched inference aligned with the
        batch-size-1 result.
        """
        time = torch.arange(x.size(2), device=x.device)
        pad = time[None, :] >= lengths[:, None]
        pad = pad[:, None]
        if x.dim() == 4:
            pad = pad[..., None]
        return x.masked_fill(pad, 0.0)

    def forward(self, x: Tensor, lengths: Tensor) -> Tuple[Tensor, Tensor]:
        if self.subsampling_type == "conv2d":
            x = x.unsqueeze(1)
        else:
            x = x.transpose(1, 2)
        cur_len = lengths
        x = self._mask_time(x, cur_len)
        for module in self.conv:
            x = module(x)
            if isinstance(module, (torch.nn.Conv1d, torch.nn.Conv2d)):
                cur_len = self.calc_output_length(cur_len, 1)
                x = self._mask_time(x, cur_len)
        if self.subsampling_type == "conv2d":
            b, _, t, _ = x.size()
            x = self.out(x.transpose(1, 2).reshape(b, t, -1))
        else:
            x = x.transpose(1, 2)
        return (x, self.calc_output_length(lengths))


class _VADMultiHeadAttention(nn.Module, ABC):
    """
    Base class of Multi-Head Attention Mechanisms.
    """

    def __init__(self, n_head: int, n_feat: int, torch_sdpa_attn=True):
        super().__init__()
        assert n_feat % n_head == 0
        self.d_k = n_feat // n_head
        self.h = n_head
        self.linear_q = nn.Linear(n_feat, n_feat)
        self.linear_k = nn.Linear(n_feat, n_feat)
        self.linear_v = nn.Linear(n_feat, n_feat)
        self.linear_out = nn.Linear(n_feat, n_feat)
        self.torch_sdpa_attn = torch_sdpa_attn

    def forward_qkv(
        self, query: Tensor, key: Tensor, value: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Projects the inputs into queries, keys, and values for multi-head attention.
        """
        b = query.size(0)
        q = self.linear_q(query).view(b, -1, self.h, self.d_k)
        k = self.linear_k(key).view(b, -1, self.h, self.d_k)
        v = self.linear_v(value).view(b, -1, self.h, self.d_k)
        return (q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))

    def forward_attention(
        self, value: Tensor, scores: Tensor, mask: Optional[Tensor]
    ) -> Tensor:
        """
        Computes the scaled dot-product attention given the projected values and scores.
        """
        b = value.size(0)
        if mask is not None:
            mask = mask.unsqueeze(1)
            scores = scores.masked_fill(mask, -10000.0)
            attn = torch.softmax(scores, dim=-1).masked_fill(mask, 0.0)
        else:
            attn = torch.softmax(scores, dim=-1)
        x = torch.matmul(attn, value)
        x = x.transpose(1, 2).reshape(b, -1, self.h * self.d_k)
        return self.linear_out(x)


class _VADRotaryPositionMultiHeadAttention(_VADMultiHeadAttention):
    """
    Rotary Position Multi-Head Attention module.
    """

    def __init__(self, *args, apply_rope_before_projections: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.apply_rope_before_projections = apply_rope_before_projections

    def rotary_qkv(self, query, key, value, pos_emb):
        b, t, _ = value.size()
        query = query.transpose(0, 1).view(t, b, self.h, self.d_k)
        key = key.transpose(0, 1).view(t, b, self.h, self.d_k)
        value = value.transpose(0, 1).view(t, b, self.h, self.d_k)
        cos, sin = pos_emb
        if self.apply_rope_before_projections:
            query, key = _VADapply_rotary_pos_emb(query, key, cos, sin, offset=0)
        q, k, v = self.forward_qkv(
            query.view(t, b, self.h * self.d_k).transpose(0, 1),
            key.view(t, b, self.h * self.d_k).transpose(0, 1),
            value.view(t, b, self.h * self.d_k).transpose(0, 1),
        )
        if not self.apply_rope_before_projections:
            order = (2, 0, 1, 3)
            restore = (1, 2, 0, 3)
            q, k = _VADapply_rotary_pos_emb(
                q.permute(*order), k.permute(*order), cos, sin
            )
            q, k = (q.permute(*restore), k.permute(*restore))
        return (q, k, v)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        pos_emb: List[Tensor],
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        b, t, _ = value.size()
        q, k, v = self.rotary_qkv(query, key, value, pos_emb)
        if self.torch_sdpa_attn:
            attn_mask = None
            if mask is not None:
                attn_mask = ~mask.unsqueeze(1)
                attn_mask = attn_mask | ~attn_mask.any(dim=-1, keepdim=True)
            attn_output = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            attn_output = attn_output.transpose(1, 2).reshape(b, t, self.h * self.d_k)
            return self.linear_out(attn_output)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1) / math.sqrt(self.d_k))
            return self.forward_attention(v, scores, mask)


class _VADPositionalEncoding(nn.Module, ABC):
    """
    Base class of Positional Encodings.
    """

    def __init__(self, dim: int, base: int):
        super().__init__()
        self.dim = dim
        self.base = base

    @abstractmethod
    def create_pe(self, length: int, device: torch.device) -> Optional[Tensor]:
        pass

    def extend_pe(self, length: int, device: torch.device):
        """
        Extends the positional encoding buffer to process longer sequences.
        """
        pe = self.create_pe(length, device)
        if pe is None:
            return
        if hasattr(self, "pe"):
            self.pe = pe
        else:
            self.register_buffer("pe", pe, persistent=False)


class _VADRotaryPositionalEmbedding(_VADPositionalEncoding):
    """
    Rotary Positional Embedding module.
    """

    def create_pe(self, length: int, device: torch.device) -> Optional[Tensor]:
        """
        Creates or extends the rotary positional encoding matrix.
        """
        if hasattr(self, "pe") and self.pe.size(0) >= 2 * length:
            return None
        positions = torch.arange(0, length, dtype=torch.float32, device=device)
        inv_freq = 1.0 / self.base ** (torch.arange(0, self.dim, 2).float() / self.dim)
        t = torch.arange(length, device=positions.device).type_as(inv_freq)
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1).to(positions.device)
        return torch.cat([emb.cos()[:, None, None, :], emb.sin()[:, None, None, :]])

    def forward(self, x: torch.Tensor) -> Tuple[Tensor, List[Tensor]]:
        cos_emb = self.pe[0 : x.shape[1]]
        half_pe = self.pe.shape[0] // 2
        sin_emb = self.pe[half_pe : half_pe + x.shape[1]]
        return (x, [cos_emb, sin_emb])


class _VADConformerConvolution(nn.Module):
    """
    Conformer Convolution module.
    """

    def __init__(self, d_model: int, kernel_size: int, norm_type: str):
        super().__init__()
        assert (kernel_size - 1) % 2 == 0
        assert norm_type in ["batch_norm", "layer_norm"]
        self.norm_type = norm_type
        self.pointwise_conv1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
        self.depthwise_conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=d_model,
            bias=True,
        )
        self.batch_norm = (
            nn.BatchNorm1d(d_model)
            if norm_type == "batch_norm"
            else nn.LayerNorm(d_model)
        )
        self.activation = nn.SiLU()
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)

    def forward(self, x: Tensor, pad_mask: Optional[Tensor] = None) -> Tensor:
        x = x.transpose(1, 2)
        x = self.pointwise_conv1(x)
        x = nn.functional.glu(x, dim=1)
        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(1), 0.0)
        x = self.depthwise_conv(x)
        if self.norm_type == "batch_norm":
            x = self.batch_norm(x)
        else:
            x = self.batch_norm(x.transpose(1, 2)).transpose(1, 2)
        x = self.activation(x)
        x = self.pointwise_conv2(x)
        return x.transpose(1, 2)


class _VADConformerFeedForward(nn.Module):
    """
    Conformer Feed Forward module.
    """

    def __init__(self, d_model: int, d_ff: int, use_bias=True):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff, bias=use_bias)
        self.activation = nn.SiLU()
        self.linear2 = nn.Linear(d_ff, d_model, bias=use_bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear2(self.activation(self.linear1(x)))


class _VADConformerLayer(nn.Module):
    """
    Conformer Layer module.
    This module combines several submodules including feed forward networks,
    depthwise separable convolution, and multi-head self-attention
    to form a single Conformer block.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        self_attention_model: str,
        n_heads: int = 16,
        conv_norm_type: str = "batch_norm",
        conv_kernel_size: int = 31,
        apply_rope_before_projections: bool = True,
    ):
        super().__init__()
        self.fc_factor = 0.5
        self.norm_feed_forward1 = nn.LayerNorm(d_model)
        self.feed_forward1 = _VADConformerFeedForward(d_model=d_model, d_ff=d_ff)
        self.norm_conv = nn.LayerNorm(d_model)
        self.conv = _VADConformerConvolution(
            d_model=d_model, kernel_size=conv_kernel_size, norm_type=conv_norm_type
        )
        self.norm_self_att = nn.LayerNorm(d_model)
        self.self_attn: nn.Module = _VADRotaryPositionMultiHeadAttention(
            n_head=n_heads,
            n_feat=d_model,
            torch_sdpa_attn=True,
            apply_rope_before_projections=apply_rope_before_projections,
        )
        self.norm_feed_forward2 = nn.LayerNorm(d_model)
        self.feed_forward2 = _VADConformerFeedForward(d_model=d_model, d_ff=d_ff)
        self.norm_out = nn.LayerNorm(d_model)

    def forward(
        self,
        x: Tensor,
        pos_emb: Union[Tensor, List[Tensor]],
        att_mask: Optional[Tensor] = None,
        pad_mask: Optional[Tensor] = None,
    ) -> Tensor:
        residual = x
        x = self.norm_feed_forward1(x)
        x = self.feed_forward1(x)
        residual = residual + x * self.fc_factor
        x = self.norm_self_att(residual)
        x = self.self_attn(x, x, x, pos_emb, mask=att_mask)
        residual = residual + x
        x = self.norm_conv(residual)
        x = self.conv(x, pad_mask=pad_mask)
        residual = residual + x
        x = self.norm_feed_forward2(residual)
        x = self.feed_forward2(x)
        residual = residual + x * self.fc_factor
        x = self.norm_out(residual)
        return x


class _VADConformerEncoder(nn.Module):
    """
    Conformer Encoder module.
    This module encapsulates the entire Conformer encoder architecture,
    consisting of a _VADStridingSubsampling layer, positional embeddings, and
    a stack of Conformer Layers.
    It serves as the main component responsible for processing speech features.
    """

    def __init__(
        self,
        feat_in: int = 64,
        n_layers: int = 16,
        d_model: int = 768,
        subsampling: str = "conv2d",
        subs_kernel_size: int = 3,
        subsampling_factor: int = 4,
        ff_expansion_factor: int = 4,
        self_attention_model: str = "rotary",
        n_heads: int = 16,
        pos_emb_max_len: int = 5000,
        conv_norm_type: str = "batch_norm",
        conv_kernel_size: int = 31,
        apply_rope_before_projections: bool = True,
        rope_base: Optional[int] = None,
    ):
        super().__init__()
        self.feat_in = feat_in
        self.feat_out = d_model
        assert (
            self_attention_model == "rotary"
        ), f"Not supported attn = {self_attention_model}"
        self.pre_encode = _VADStridingSubsampling(
            subsampling=subsampling,
            kernel_size=subs_kernel_size,
            subsampling_factor=subsampling_factor,
            feat_in=feat_in,
            feat_out=d_model,
            conv_channels=d_model,
        )
        self.pos_emb_max_len = pos_emb_max_len
        self.pos_enc: _VADPositionalEncoding = _VADRotaryPositionalEmbedding(
            d_model // n_heads, pos_emb_max_len if rope_base is None else rope_base
        )
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            layer = _VADConformerLayer(
                d_model=d_model,
                d_ff=d_model * ff_expansion_factor,
                self_attention_model=self_attention_model,
                n_heads=n_heads,
                conv_norm_type=conv_norm_type,
                conv_kernel_size=conv_kernel_size,
                apply_rope_before_projections=apply_rope_before_projections,
            )
            self.layers.append(layer)

    def forward(self, audio_signal: Tensor, length: Tensor):
        if not hasattr(self.pos_enc, "pe"):
            self.pos_enc.extend_pe(self.pos_emb_max_len, audio_signal.device)
        audio_signal, length = self.pre_encode(
            x=audio_signal.transpose(1, 2), lengths=length
        )
        max_len = audio_signal.size(1)
        audio_signal, pos_emb = self.pos_enc(x=audio_signal)
        pad_mask = torch.arange(0, max_len, device=audio_signal.device).expand(
            length.size(0), -1
        ) < length.unsqueeze(-1)
        att_mask = None
        if audio_signal.shape[0] > 1:
            att_mask = pad_mask.unsqueeze(1).repeat([1, max_len, 1])
            att_mask = torch.logical_and(att_mask, att_mask.transpose(1, 2))
            att_mask = ~att_mask
        pad_mask = ~pad_mask
        for layer in self.layers:
            audio_signal = layer(
                x=audio_signal, pos_emb=pos_emb, att_mask=att_mask, pad_mask=pad_mask
            )
        return (audio_signal.transpose(1, 2), length)


def _kwargs(section: dict) -> dict:
    return {k: v for k, v in section.items() if k != "_target_"}


class _GigaAMVAD(nn.Module):
    """Conformer VAD on shared ASR features, with independent 10-second windows."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = omegaconf.OmegaConf.create(cfg)
        self.preprocessor = FeatureExtractor(**_kwargs(cfg["preprocessor"]))
        self.encoder = _VADConformerEncoder(**_kwargs(cfg["encoder"]))
        self.head = CTCHead(**_kwargs(cfg["head"]))
        self.step_sec = (
            cfg["encoder"]["subsampling_factor"]
            * self.preprocessor.hop_length
            / SAMPLE_RATE
        )

    def forward(self, features: Tensor, lengths: Tensor) -> Tensor:
        encoded, _ = self.encoder(features, lengths)
        return self.head.decoder_layers(encoded)[:, 0]

    @torch.inference_mode()
    def speech_probs(self, audio: Tensor, batch_size: int = 32) -> Tensor:
        return speech_probabilities(
            audio, self.preprocessor, self, batch_size, self.cfg
        )


@torch.inference_mode()
def speech_probabilities(audio, preprocessor, forward, batch_size=32, cfg=None):
    subsampling = cfg.encoder.subsampling_factor
    hop = preprocessor.hop_length
    step_samples = subsampling * hop
    min_samples = (
        preprocessor.n_fft // 2 + 1 if preprocessor.center else preprocessor.n_fft
    )
    if audio.numel() < min_samples:
        return torch.empty(0, dtype=torch.float32, device="cpu")
    device = next(preprocessor.buffers()).device
    full_features = None
    if preprocessor.center or preprocessor.n_fft != preprocessor.win_length:
        length = torch.tensor([audio.numel()], device=device)
        waveform = audio.to(device=device, dtype=torch.float32)
        full_features, _ = preprocessor(waveform[None], length)
        frames = full_features.size(-1)
    else:
        frames = int(preprocessor.out_len(torch.tensor([audio.numel()]))[0])

    def feature_frames(start, count):
        if full_features is not None:
            return full_features[:, :, start : start + count]
        sample_start = start * hop
        sample_count = (count - 1) * hop + preprocessor.n_fft
        chunk = audio[sample_start : sample_start + sample_count].to(
            device=device, dtype=torch.float32
        )
        lengths = torch.tensor([sample_count], device=device)
        features, _ = preprocessor(chunk[None], lengths)
        return features

    window_steps = round(cfg.vad.window_sec * SAMPLE_RATE / step_samples)
    window = window_steps * subsampling
    complete, tail_frames = divmod(frames, window)
    probs = []
    for begin in range(0, complete, batch_size):
        start = begin * window
        count = min(batch_size, complete - begin) * window
        features = feature_frames(start, count)
        batch = features[0].reshape(features.shape[1], -1, window).transpose(0, 1)
        lengths = torch.full([batch.shape[0]], window, device=device)
        probs.append(torch.sigmoid(forward(batch, lengths)).reshape(-1))
    if tail_frames:
        tail = feature_frames(complete * window, tail_frames)
        lengths = torch.tensor([tail.shape[-1]], device=device)
        probs.append(torch.sigmoid(forward(tail, lengths))[0])
    return torch.cat(probs).float().cpu()


def speech_timestamps(
    probs: np.ndarray,
    step_sec: float,
    duration: float,
    threshold: float = 0.5,
    neg_threshold: float = 0.35,
    min_speech_duration: float = 0.1,
    min_silence_duration: float = 0.1,
) -> List[Tuple[float, float]]:
    """Speech intervals in seconds, using hysteresis and the native model grid."""
    min_silence_steps = math.ceil(min_silence_duration / step_sec - 1e-09)
    steps_per_sec = 1 / step_sec
    speeches: List[Tuple[float, float]] = []
    triggered, start, temp_end = (False, 0, None)
    for step, prob in enumerate(probs.tolist()):
        if prob >= threshold:
            temp_end = None
            if not triggered:
                triggered, start = (True, step)
            continue
        if prob < neg_threshold and triggered:
            if temp_end is None:
                temp_end = step
            if step - temp_end + 1 < min_silence_steps:
                continue
            if (temp_end - start) * step_sec > min_speech_duration:
                speeches.append((start / steps_per_sec, temp_end / steps_per_sec))
            temp_end, triggered = (None, False)
    if triggered and duration - start / steps_per_sec > min_speech_duration:
        speeches.append((start / steps_per_sec, duration))
    return speeches


def _min_prob_cuts(
    start: float,
    end: float,
    probs: np.ndarray,
    steps_per_sec: float,
    limit: float,
    margin: float,
) -> List[float]:
    """Split long speech at minimum-probability steps while respecting margins."""
    if end - start <= limit:
        return []
    parts = math.ceil((end - start) / limit)
    steps = [
        k
        for k in range(
            math.ceil((start + margin) * steps_per_sec - 1e-09),
            math.ceil((end - margin) * steps_per_sec - 1e-09),
        )
        if math.ceil((k / steps_per_sec - start) / limit)
        + math.ceil((end - k / steps_per_sec) / limit)
        == parts
    ]
    if not steps:
        return [start + (end - start) * q / parts for q in range(1, parts)]
    cut = min(steps, key=lambda k: probs[k]) / steps_per_sec
    return [
        *_min_prob_cuts(start, cut, probs, steps_per_sec, limit, margin),
        cut,
        *_min_prob_cuts(cut, end, probs, steps_per_sec, limit, margin),
    ]


def _segment_audio_file(
    wav_file: str,
    sr: int,
    merge_gap: float = 0.7,
    pad: float = 0.2,
    strict_limit_duration: float = 30.0,
    device: torch.device = torch.device("cpu"),
    vad_batch_size: int = 32,
    vad=None,
    threshold: float = 0.5,
    neg_threshold: float = 0.35,
    min_speech_duration: float = 0.1,
    min_silence_duration: float = 0.1,
) -> Tuple[List[torch.Tensor], List[Tuple[float, float]]]:
    """Merge padded speech; split long segments at pauses or low scores."""
    audio = load_audio(wav_file)
    if isinstance(vad, _GigaAMVAD):
        probs = vad.speech_probs(audio, batch_size=vad_batch_size).numpy()
        step_sec = vad.step_sec
    else:
        probs = np.asarray(vad(audio))
        step_sec = 0.04
    total = audio.shape[0] / sr
    speech = speech_timestamps(
        probs,
        step_sec,
        total,
        threshold,
        neg_threshold,
        min_speech_duration,
        min_silence_duration,
    )
    inner = strict_limit_duration - max(2 * pad, merge_gap) - 0.001
    margin = 0.1 * strict_limit_duration
    segs: List[Tuple[float, float]] = []
    for start, end in speech:
        cuts = _min_prob_cuts(start, end, probs, 1 / step_sec, inner, margin)
        edges = [start, *cuts, end]
        segs += list(zip(edges, edges[1:]))
    groups: List[List[int]] = []
    for q in range(len(segs)):
        if groups and segs[q][0] - segs[q - 1][1] <= merge_gap + 1e-09:
            groups[-1][1] = q
        else:
            groups.append([q, q])
    boundaries: List[Tuple[float, float]] = []
    for i, j in groups:
        start, end = (max(0.0, segs[i][0] - pad), min(total, segs[j][1] + pad))
        k = i
        while end - start > strict_limit_duration + 1e-09:
            cands = []
            for m in range(k, j):
                mid = (segs[m][1] + segs[m + 1][0]) / 2
                if mid - start > strict_limit_duration + 1e-09:
                    break
                cands.append((segs[m + 1][0] - segs[m][1], mid, m))
            _, mid, m = max(cands)
            boundaries.append((start, mid))
            start, k = (mid, m + 1)
        boundaries.append((start, end))
    segments = [audio[round(s * sr) : round(e * sr)] for s, e in boundaries]
    return (segments, boundaries)


@dataclass
class Segment:
    text: str
    start: float
    end: float
    words: Optional[List[Word]] = None


@dataclass
class LongformTranscriptionResult:
    segments: List[Segment]

    @property
    def words(self) -> List[Word]:
        """Flatten all words from all segments."""
        result = []
        for seg in self.segments:
            if seg.words:
                result.extend(seg.words)
        return result

    @property
    def has_word_timestamps(self) -> bool:
        return bool(self.segments) and self.segments[0].words is not None

    @property
    def text(self) -> str:
        return " ".join((s.text for s in self.segments))

    def __str__(self) -> str:
        return self.text

    def __iter__(self):
        return iter(self.segments)

    def __len__(self) -> int:
        return len(self.segments)


def _load_vad_from_assets(weights_path, config_path, device):
    from safetensors.torch import load_file

    with open(config_path, encoding="utf-8") as source:
        cfg = json.load(source)
    vad = _GigaAMVAD(cfg)
    vad.load_state_dict(load_file(str(weights_path), device="cpu"), strict=True)
    return vad.eval().to(device=device, dtype=torch.float32)


@torch.inference_mode()
def _transcribe_longform(
    model,
    wav_file: str,
    word_timestamps: bool = False,
    fr_batch_size: int = 16,
    fr_num_workers: int = 0,
    language=None,
    future_context_ms=None,
    *,
    merge_gap: float = 0.7,
    pad: float = 0.2,
    strict_limit_duration: float = 30.0,
    vad_batch_size: int = 32,
    vad=None,
    threshold: float = 0.5,
    neg_threshold: float = 0.35,
    min_speech_duration: float = 0.1,
    min_silence_duration: float = 0.1,
    **kwargs,
) -> Union[LongformTranscriptionResult, Dict[str, LongformTranscriptionResult]]:
    """Transcribe VAD-segmented audio in batches with optional word timestamps."""
    segments, boundaries = _segment_audio_file(
        wav_file,
        SAMPLE_RATE,
        merge_gap=merge_gap,
        pad=pad,
        strict_limit_duration=strict_limit_duration,
        device=model._device,
        vad_batch_size=vad_batch_size,
        vad=vad,
        threshold=threshold,
        neg_threshold=neg_threshold,
        min_speech_duration=min_speech_duration,
        min_silence_duration=min_silence_duration,
        **kwargs,
    )
    result_segments: Dict[str, List[Segment]] = (
        {name: [] for name in cast(nn.ModuleDict, model.heads)}
        if hasattr(model, "heads")
        else {"": []}
    )
    if not segments:
        results = {
            name: LongformTranscriptionResult(segments=items)
            for name, items in result_segments.items()
        }
        return results[""] if "" in results else results
    ds = AudioDataset(segments)
    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=fr_batch_size,
        shuffle=False,
        collate_fn=AudioDataset.collate,
        num_workers=fr_num_workers,
    )
    idx = 0
    for wav_pad, wav_lens in dl:
        wav_pad = wav_pad.to(device=model._device, dtype=torch.float32)
        wav_lens = wav_lens.to(model._device)
        encoded, encoded_len = model.forward(
            wav_pad, wav_lens, language, future_context_ms=future_context_ms
        )
        decoded = model._decode(encoded, encoded_len, wav_lens, word_timestamps)
        batches = decoded if isinstance(decoded, dict) else {"": decoded}
        for name, items in batches.items():
            for offset, (text, words) in enumerate(items):
                seg_start, seg_end = boundaries[idx + offset]
                word_segments = (
                    [
                        Word(
                            text=w.text,
                            start=round(w.start + seg_start, 3),
                            end=round(w.end + seg_start, 3),
                        )
                        for w in words or []
                    ]
                    if word_timestamps
                    else None
                )
                result_segments[name].append(
                    Segment(
                        text=text, start=seg_start, end=seg_end, words=word_segments
                    )
                )
        idx += wav_pad.shape[0]
    results = {
        name: LongformTranscriptionResult(segments=items)
        for name, items in result_segments.items()
    }
    return results[""] if "" in results else results
