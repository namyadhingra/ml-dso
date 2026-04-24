#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Tests for data_helpers utilities, including DictCollatorWithPadding."""
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from transformers import ProcessorMixin

from data.data_helpers import DictCollatorWithPadding


class TestDictCollatorWithPadding:
    """Tests for DictCollatorWithPadding — covers both LLM and VLM paths."""

    @pytest.fixture
    def mock_processor(self):
        """Mock VLM processor with a nested tokenizer whose pad returns fixed tensors."""
        processor = Mock(spec=ProcessorMixin)
        processor.tokenizer = Mock()
        processor.tokenizer.pad_token_id = 0
        processor.tokenizer.deprecation_warnings = {}
        processor.tokenizer.pad = Mock(return_value={
            'input_ids': torch.tensor([[1, 2, 3], [1, 2, 0]]),
            'attention_mask': torch.tensor([[1, 1, 1], [1, 1, 0]]),
        })
        return processor

    @pytest.fixture
    def mock_tokenizer(self):
        """Mock LLM tokenizer with a pad method returning fixed tensors."""
        tokenizer = Mock()
        tokenizer.pad_token_id = 0
        tokenizer.deprecation_warnings = {}
        # DataCollatorWithPadding calls tokenizer.pad internally
        tokenizer.pad = Mock(return_value={
            'input_ids': torch.tensor([[1, 2, 3], [1, 2, 0]]),
            'attention_mask': torch.tensor([[1, 1, 1], [1, 1, 0]]),
        })
        return tokenizer

    def _make_llm_batch(self, sizes):
        """Build a minimal LLM batch with variable-length sequences."""
        return [
            {
                'input_ids': list(range(n)),
                'attention_mask': [1] * n,
                'fairness_labels': 'label',
            }
            for n in sizes
        ]

    def _make_vlm_batch(self, patch_counts):
        """Build a minimal VLM batch where each sample has a different number of patches."""
        dim = 8
        return [
            {
                'input_ids': [1, 2, 3],
                'attention_mask': [1, 1, 1],
                'pixel_values': np.random.rand(n, dim).astype(np.float32),
                'image_grid_thw': np.array([[1, 2, n // 2]], dtype=np.int64),
                'fairness_labels': 'label',
            }
            for n in patch_counts
        ]

    # LLM collator tests
    def test_llm_text_fields_are_tensors(self, mock_tokenizer):
        """LLM path: input_ids and attention_mask must come back as tensors."""
        collator = DictCollatorWithPadding(tokenizer=mock_tokenizer)
        batch = collator(self._make_llm_batch([3, 2]))

        assert isinstance(batch['input_ids'], torch.Tensor)
        assert isinstance(batch['attention_mask'], torch.Tensor)

    def test_llm_metadata_is_list(self, mock_tokenizer):
        """LLM path: non-tensor fields must be collected as a Python list."""
        collator = DictCollatorWithPadding(tokenizer=mock_tokenizer)
        batch = collator(self._make_llm_batch([3, 2]))

        assert isinstance(batch['fairness_labels'], list)
        assert len(batch['fairness_labels']) == 2

    def test_llm_no_pixel_values(self, mock_tokenizer):
        """LLM path: pixel_values must not appear in the output batch."""
        collator = DictCollatorWithPadding(tokenizer=mock_tokenizer)
        batch = collator(self._make_llm_batch([3, 2]))

        assert 'pixel_values' not in batch

    def test_single_element_llm_batch(self, mock_tokenizer):
        """LLM path: a batch of one must not raise and must return tensors."""
        collator = DictCollatorWithPadding(tokenizer=mock_tokenizer)
        batch = collator(self._make_llm_batch([3]))

        assert isinstance(batch['input_ids'], torch.Tensor)
        assert isinstance(batch['attention_mask'], torch.Tensor)
        assert isinstance(batch['fairness_labels'], list)
        assert len(batch['fairness_labels']) == 1
    
    # VLM collator tests
    def test_vlm_pixel_values_are_concatenated(self, mock_processor):
        """pixel_values must be cat-ed along dim 0 — shapes differ per image."""
        patch_counts = [4, 6]  # deliberately different
        collator = DictCollatorWithPadding(processor=mock_processor)
        batch = collator(self._make_vlm_batch(patch_counts))

        assert isinstance(batch['pixel_values'], torch.Tensor)
        # total patches = 4 + 6, embedding dim = 8
        assert batch['pixel_values'].shape == (10, 8)

    def test_vlm_image_grid_thw_is_concatenated(self, mock_processor):
        """image_grid_thw must be cat-ed along dim 0 → shape [batch, 3]."""
        patch_counts = [4, 6]
        collator = DictCollatorWithPadding(processor=mock_processor)
        batch = collator(self._make_vlm_batch(patch_counts))

        assert isinstance(batch['image_grid_thw'], torch.Tensor)
        assert batch['image_grid_thw'].shape == (2, 3)  # 2 images, (t, h, w)

    def test_vlm_text_fields_are_padded(self, mock_processor):
        """VLM path: input_ids and attention_mask must be padded tensors."""
        collator = DictCollatorWithPadding(processor=mock_processor)
        batch = collator(self._make_vlm_batch([4, 6]))

        assert isinstance(batch['input_ids'], torch.Tensor)
        assert isinstance(batch['attention_mask'], torch.Tensor)

    def test_vlm_metadata_is_list(self, mock_processor):
        """VLM path: non-tensor fields must be collected as a Python list."""
        collator = DictCollatorWithPadding(processor=mock_processor)
        batch = collator(self._make_vlm_batch([4, 6]))

        assert isinstance(batch['fairness_labels'], list)
        assert len(batch['fairness_labels']) == 2

    def test_single_element_vlm_batch(self, mock_processor):
        """VLM path: a batch of one must not raise; pixel_values and image_grid_thw shapes correct."""
        collator = DictCollatorWithPadding(processor=mock_processor)
        batch = collator(self._make_vlm_batch([4]))

        assert isinstance(batch['pixel_values'], torch.Tensor)
        assert batch['pixel_values'].shape == (4, 8)
        assert isinstance(batch['image_grid_thw'], torch.Tensor)
        assert batch['image_grid_thw'].shape == (1, 3)

    # Constructor guard test
    def test_raises_without_tokenizer_or_processor(self):
        """Constructor must raise ValueError when neither tokenizer nor processor is given."""
        with pytest.raises(ValueError, match="At least one"):
            DictCollatorWithPadding()
