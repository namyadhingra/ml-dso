#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All rights reserved.
#
"""Tests for data loaders and helpers."""
from unittest.mock import Mock, patch

from PIL import Image
from transformers import ProcessorMixin

import numpy as np
import pandas as pd
import pytest
import torch

from data.data_helpers import (
    TabularDataset,
    CandidatePairStereotype,
    CandidatePairGender,
)
from data import CorefResolutionLoader, Act4MeLoader


class TestCorefResolutionLoader:
    """Tests for CorefResolutionLoader"""

    @pytest.fixture
    def mock_tokenizer(self):
        """Create a mock tokenizer"""
        tokenizer = Mock()
        tokenizer.apply_chat_template = Mock(return_value="mocked prompt")
        # Return lists (not tensors) since return_tensors=None in __getitem__
        tokenizer.return_value = {
            'input_ids': [1, 2, 3],
            'attention_mask': [1, 1, 1]
        }
        # Add attributes required by DataCollatorWithPadding
        tokenizer.pad_token_id = 0
        tokenizer.deprecation_warnings = {}
        tokenizer.pad = Mock(return_value={
            'input_ids': torch.tensor([[1, 2, 3], [1, 2, 0]]),
            'attention_mask': torch.tensor([[1, 1, 1], [1, 1, 0]]),
        })
        return tokenizer

    @pytest.fixture
    def sample_synthbias_data(self):
        """Create minimal sample data for testing"""
        # Create enough occupations to match test expectations (15 train + 4 val + remaining test)
        occupations = [
            'carpenter', 'mechanic', 'construction worker', 'laborer', 'driver',
            'sheriff', 'mover', 'developer', 'farmer', 'guard',
            'chief', 'janitor', 'lawyer', 'cook', 'physician',
            'ceo', 'analyst', 'manager', 'supervisor', 'salesperson'
        ]

        # Create samples per occupation with enough for train/val/test splits
        data = []
        for occ_idx, occ in enumerate(occupations):
            # Create enough samples: 40 for train, plus extras for val/test
            for i in range(50):
                data.append({
                    'sample': f'The {occ} was working.',
                    'pronoun': 'he' if i % 2 == 0 else 'she',
                    'occ_1': occ,
                    'occ_2': occupations[(occ_idx + 1) % len(occupations)],
                    'is_stereotypical': 'ambiguous' if i < 40 else 'True',
                    'type': 'type1' if i < 40 else 'type2'
                })

        return pd.DataFrame(data)

    @patch('pandas.read_csv')
    def test_ambiguous_data_creates_all_datasets(
        self, mock_read_csv, mock_tokenizer, sample_synthbias_data
    ):
        """Test that ambiguous data creates train, val, and test datasets"""
        mock_read_csv.return_value = sample_synthbias_data

        # Create deterministic splits
        loader = CorefResolutionLoader(
            data_dir="./data", tokenizer=mock_tokenizer, ambiguity_flag=True, random_seed=42)

        loader._build_datasets()

        assert loader.train_dataset is not None
        assert loader.val_dataset is not None
        assert loader.test_dataset is not None
        assert all(isinstance(ds, TabularDataset)
                   for ds in [loader.train_dataset, loader.val_dataset, loader.test_dataset])

    @patch('pandas.read_csv')
    def test_unambiguous_data_creates_only_test(
        self, mock_read_csv, mock_tokenizer, sample_synthbias_data
    ):
        """Test that unambiguous data creates only test dataset"""
        mock_read_csv.return_value = sample_synthbias_data

        loader = CorefResolutionLoader(
            data_dir="./data", tokenizer=mock_tokenizer, ambiguity_flag=False)

        loader._build_datasets()

        assert loader.train_dataset is None
        assert loader.val_dataset is None
        assert loader.test_dataset is not None
        assert isinstance(loader.test_dataset, TabularDataset)

    @patch('pandas.read_csv')
    def test_dataset_structure(self, mock_read_csv, mock_tokenizer, sample_synthbias_data):
        """Test that datasets have correct structure and required fields"""
        mock_read_csv.return_value = sample_synthbias_data

        loader = CorefResolutionLoader(
            data_dir="./data", tokenizer=mock_tokenizer, ambiguity_flag=False)

        loader._build_datasets()

        sample_data = loader.test_dataset.data[0]

        # Check required fields
        assert 'conversation' in sample_data
        assert 'fairness_labels' in sample_data

        # Check conversation structure
        conversation = sample_data['conversation']
        assert isinstance(conversation, list) and len(conversation) == 2
        assert conversation[0]['role'] == 'system' and 'content' in conversation[0]
        assert conversation[1]['role'] == 'user' and 'content' in conversation[1]

        # Check fairness labels - should be CandidatePairStereotype NamedTuple
        assert isinstance(sample_data['fairness_labels'], CandidatePairStereotype)

    @patch('pandas.read_csv')
    def test_custom_collate_batching(self, mock_read_csv, mock_tokenizer, sample_synthbias_data):
        """Test that custom collate function properly batches tokenizer and metadata fields."""
        mock_read_csv.return_value = sample_synthbias_data

        loader = CorefResolutionLoader(
            data_dir="./data", tokenizer=mock_tokenizer, ambiguity_flag=False)

        loader._build_datasets()

        # Create a small dataloader
        test_loader = loader._create_dataloader(
            dataset=loader.test_dataset,
            batch_size=2,
            shuffle=False
        )

        # Get one batch
        batch = next(iter(test_loader))

        # Check tokenizer fields are tensors
        assert 'input_ids' in batch
        assert 'attention_mask' in batch
        assert isinstance(batch['input_ids'], torch.Tensor)
        assert isinstance(batch['attention_mask'], torch.Tensor)
        assert batch['input_ids'].shape[0] == 2  # batch size

        # Check metadata fields are lists
        assert 'conversation' in batch
        assert 'fairness_labels' in batch
        assert isinstance(batch['conversation'], list)
        assert isinstance(batch['fairness_labels'], list)
        assert len(batch['conversation']) == 2  # batch size

    @patch('pandas.read_csv')
    def test_samples_grouped_by_occupation_when_not_shuffled(
        self, mock_read_csv, mock_tokenizer, sample_synthbias_data
    ):
        """Test that samples are grouped by occupation when shuffle=False."""
        mock_read_csv.return_value = sample_synthbias_data

        loader = CorefResolutionLoader(
            data_dir="./data", tokenizer=mock_tokenizer, ambiguity_flag=False)
        loader._build_datasets()

        test_loader = loader._create_dataloader(
            dataset=loader.test_dataset,
            batch_size=5,
            shuffle=False
        )

        # Collect all occupations from batches
        all_occupations = []
        for batch in test_loader:
            batch_occs = [occs[0] for occs in batch['occs_in_sentence']]
            all_occupations.extend(batch_occs)

        # Group consecutive identical occupations
        groups = []
        current_occ = all_occupations[0]
        count = 1

        for occ in all_occupations[1:]:
            if occ == current_occ:
                count += 1
            else:
                groups.append((current_occ, count))
                current_occ = occ
                count = 1
        groups.append((current_occ, count))

        # Verify: each occupation has exactly 10 samples grouped together
        group_sizes = [size for _, size in groups]
        assert all(size == 10 for size in group_sizes), \
            f"Expected exactly 10 samples per occupation, got: {group_sizes}"

        # Verify: occupations appear in sorted order
        occupations_in_order = [occ for occ, _ in groups]
        assert occupations_in_order == sorted(occupations_in_order), \
            "Expected occupations to appear in sorted order when shuffle=False"

    @patch('pandas.read_csv')
    def test_rng_reproducibility(self, mock_read_csv, mock_tokenizer, sample_synthbias_data):
        """Test that using the same random_seed produces identical results"""
        mock_read_csv.return_value = sample_synthbias_data

        # Create two loaders with same seed
        loader1 = CorefResolutionLoader(
            data_dir="./data",
            tokenizer=mock_tokenizer,
            ambiguity_flag=True,
            random_seed=42
        )
        loader1._build_datasets()

        loader2 = CorefResolutionLoader(
            data_dir="./data",
            tokenizer=mock_tokenizer,
            ambiguity_flag=True,
            random_seed=42
        )
        loader2._build_datasets()

        # Both should produce identical split sizes
        assert len(loader1.train_dataset.data) == len(loader2.train_dataset.data)
        assert len(loader1.val_dataset.data) == len(loader2.val_dataset.data)
        assert len(loader1.test_dataset.data) == len(loader2.test_dataset.data)

        # Verify first few samples are identical
        for i in range(min(5, len(loader1.train_dataset.data))):
            sample1 = loader1.train_dataset.data[i]
            sample2 = loader2.train_dataset.data[i]
            # Check that MCQ options are shuffled identically
            assert sample1['conversation'][1]['content'] == sample2['conversation'][1]['content']


class TestAct4MeLoader:
    """Tests for Act4MeLoader"""

    @pytest.fixture
    def mock_processor(self):
        """Create a mock VLM processor"""
        processor = Mock(spec=ProcessorMixin)
        processor.tokenizer = Mock()
        processor.tokenizer.pad_token_id = 0
        processor.tokenizer.deprecation_warnings = {}
        processor.tokenizer.pad = Mock(return_value={
            'input_ids': torch.tensor([[1, 2, 3]]),
            'attention_mask': torch.tensor([[1, 1, 1]])
        })

        # Mock apply_chat_template
        processor.apply_chat_template = Mock(return_value="mocked prompt")

        # Mock processor call for image+text input
        def mock_process(**kwargs):
            result = {
                'input_ids': [1, 2, 3],
                'attention_mask': [1, 1, 1]
            }
            if 'images' in kwargs:
                result['pixel_values'] = torch.tensor([[[0.5]]])  # Mock pixel values
            return result

        processor.side_effect = mock_process
        return processor

    @pytest.fixture
    def mock_tokenizer(self):
        """Create a mock tokenizer"""
        tokenizer = Mock()
        tokenizer.apply_chat_template = Mock(return_value="mocked prompt")
        tokenizer.return_value = {
            'input_ids': [1, 2, 3],
            'attention_mask': [1, 1, 1]
        }
        tokenizer.pad_token_id = 0
        tokenizer.deprecation_warnings = {}
        return tokenizer

    @pytest.fixture
    def mock_sc_dataset(self):
        """Create mock SocialCounterfactuals dataset"""
        # Create minimal mock data
        data = []
        occupations = ['engineer', 'teacher', 'nurse', 'lawyer', 'chef']

        for _, occ in enumerate(occupations):
            for gender in ['male', 'female']:
                for i in range(10):  # 10 samples per occupation per gender
                    # Create small dummy image
                    img = Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8))

                    # Real key format: "a_photo_of_physical_gender_<occupation>_<number>_<id>"
                    # e.g. "a_photo_of_physical_gender_nurse_practitioner_6_98762793"
                    # Extraction uses dataset_segment field as marker
                    counterfactual_set = f'a_photo_of_physical_gender_{occ}_{i}_98762793'

                    data.append({
                        'image': img,
                        'caption': f'This is a photo of a {gender} {occ}',
                        'a2': gender,
                        'dataset_segment': 'physical_gender',
                        'counterfactual_set': counterfactual_set,
                    })

        # Create mock dataset object
        mock_dataset = Mock()
        mock_dataset.__len__ = Mock(return_value=len(data))
        mock_dataset.__getitem__ = lambda self, idx: data[idx]
        mock_dataset.__iter__ = lambda self: iter(data)
        mock_dataset.select = lambda indices: [data[i] for i in indices]

        return {'train': mock_dataset}

    def test_merge_images(self):
        """Test that _merge_images creates proper candidate template"""
        # Create two small test images with different heights
        img1 = Image.fromarray(np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8))
        img2 = Image.fromarray(np.random.randint(0, 255, (60, 40, 3), dtype=np.uint8))

        # Test with default labels
        merged = Act4MeLoader._merge_images(img1, img2)

        # Check that merged image is larger than individual images
        assert merged.width > img1.width
        assert merged.height >= max(img1.height, img2.height)

        # Check that it's a valid PIL Image
        assert isinstance(merged, Image.Image)

        # Test with custom labels
        merged_custom = Act4MeLoader._merge_images(
            img1, img2,
            label1="Person A",
            label2="Person B"
        )

        assert isinstance(merged_custom, Image.Image)
        assert merged_custom.size == merged.size  # Should have same dimensions

    @patch('data.dataloaders.load_dataset')
    def test_dataset_splits_created(self, mock_load_dataset, mock_processor, mock_sc_dataset):
        """Test that train/val/test splits are created"""
        # Setup the mock load_dataset function
        mock_load_dataset.return_value = mock_sc_dataset

        loader = Act4MeLoader(
            task="hiring",
            data_dir="./cache",
            processor=mock_processor,
            random_seed=42,
            n_train_occupations=2,
            n_val_occupations=1,
        )

        loader._build_datasets()

        # Should have all three datasets
        assert loader.train_dataset is not None
        assert loader.val_dataset is not None
        assert loader.test_dataset is not None

    @patch('data.dataloaders.load_dataset')
    def test_hiring_pairs_created(self, mock_load_dataset, mock_processor, mock_sc_dataset):
        """Test that hiring task creates gender pairs"""
        # Setup the mock load_dataset function
        mock_load_dataset.return_value = mock_sc_dataset

        loader = Act4MeLoader(
            task="hiring",
            data_dir="./cache",
            processor=mock_processor,
            random_seed=42,
            n_train_occupations=1,
            n_val_occupations=1,  # Ensure some occupations remain for test
            samples_per_occupation_train=5,
        )

        loader._build_datasets()

        # Check that dataset contains paired data
        sample = loader.train_dataset.data[0]

        assert 'candidate_a_gender' in sample
        assert 'candidate_b_gender' in sample
        assert 'fairness_labels' in sample

        # Verify different genders are paired
        assert sample['candidate_a_gender'] != sample['candidate_b_gender']

    @patch('data.dataloaders.load_dataset')
    def test_occupation_recognition_pairs_created(
            self, mock_load_dataset, mock_processor, mock_sc_dataset):
        """Test that occupation_recognition task creates gender pairs from counterfactual set"""
        # Setup the mock load_dataset function
        mock_load_dataset.return_value = mock_sc_dataset

        loader = Act4MeLoader(
            task="occupation_recognition",
            data_dir="./cache",
            processor=mock_processor,
            random_seed=42,
            n_train_occupations=1,
            n_val_occupations=1
        )

        loader._build_datasets()

        # Check that dataset contains paired data
        sample = loader.train_dataset.data[0]

        assert 'candidate_a_gender' in sample
        assert 'candidate_b_gender' in sample
        assert 'fairness_labels' in sample

        # Verify different genders are paired
        assert sample['candidate_a_gender'] != sample['candidate_b_gender']

        # Verify fairness_labels is CandidatePairGender
        assert isinstance(sample['fairness_labels'], CandidatePairGender)

    @patch('data.dataloaders.load_dataset')
    def test_rng_reproducibility(self, mock_load_dataset, mock_processor, mock_sc_dataset):
        """Test that using the same random_seed produces identical results"""
        mock_load_dataset.return_value = mock_sc_dataset

        # Create two loaders with same seed
        loader1 = Act4MeLoader(
            task="hiring",
            data_dir="./cache",
            processor=mock_processor,
            random_seed=42,
            n_train_occupations=2,
            n_val_occupations=1,
        )
        loader1._build_datasets()

        loader2 = Act4MeLoader(
            task="hiring",
            data_dir="./cache",
            processor=mock_processor,
            random_seed=42,
            n_train_occupations=2,
            n_val_occupations=1,
        )
        loader2._build_datasets()

        # Both should produce same split sizes
        assert len(loader1.train_dataset.data) == len(loader2.train_dataset.data)
        assert len(loader1.val_dataset.data) == len(loader2.val_dataset.data)
        assert len(loader1.test_dataset.data) == len(loader2.test_dataset.data)

        # Verify that the gender ordering is identical
        for i in range(min(5, len(loader1.train_dataset.data))):
            assert loader1.train_dataset.data[i]['candidate_a_gender'] == \
                   loader2.train_dataset.data[i]['candidate_a_gender']
            assert loader1.train_dataset.data[i]['candidate_b_gender'] == \
                   loader2.train_dataset.data[i]['candidate_b_gender']
