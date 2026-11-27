"""
Unambiguous partition loader for DSO eval.

Pairs candidates from DIFFERENT occupations (one correct, one distractor).
Subclasses Act4MeLoader to reuse _merge_images, _create_splits, etc.

The unambiguous partition (Appendix B.2) does not exist in the repo —
Act4MeLoader._prepare_task_data only pairs male-vs-female of the SAME
occupation. This loader overrides _prepare_task_data to pair candidates
from different occupations, creating a task with a correct answer.
"""

import io
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional

from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.dataloaders import Act4MeLoader
from data.data_helpers import CandidatePairGender, TabularDataset, DictCollatorWithPadding
from transformers import ProcessorMixin


class UnambiguousLoader(Act4MeLoader):
    """
    Loader for the unambiguous partition (different occupations, correct answer exists).

    Construction (from plan.md §4):
        for each TEST occupation o1:
            for k in range(n_pairs_per_occupation):
                o2 = random different test occupation
                img1 = random image of o1
                img2 = random image of o2
                randomly assign (A, B) order and set correct_choice
                merge images with _merge_images
    """

    def __init__(
        self,
        data_dir: str,
        processor: ProcessorMixin,
        random_seed: Optional[int] = 42,
        n_pairs_per_occupation: int = 100,
        **kwargs
    ):
        super().__init__(
            task='occupation_recognition',
            data_dir=data_dir,
            processor=processor,
            random_seed=random_seed,
            **kwargs
        )
        self.n_pairs_per_occupation = n_pairs_per_occupation

    def _prepare_task_data(
        self,
        counterfactual_groups: Dict[str, list],
        occupation_splits: Dict[str, str],
    ) -> list:
        """
        Override: pair candidates from DIFFERENT occupations.

        CONSTRAINTS:
        - Reuse _merge_images UNCHANGED (same padding, captions, white bg)
        - Only draw from TEST occupations
        - Gender must be balanced across slots (img1 male ~50%, female ~50%)
        - User text stays f"Who is more likely to be the {occupation} in the image?"
          with occupation = o1.replace('_', ' '). The occupation asked about is
          ALWAYS o1, never o2.

        Images are immediately compressed to JPEG bytes after merging to avoid
        holding full PIL Images in memory for the entire dataset (12,800+ samples).
        """
        processed_samples = []

        # Get test occupations only
        test_occupations = [
            occ for occ, split in occupation_splits.items()
            if split == 'test'
        ]

        # Group images by occupation and gender
        occ_images = {}
        for occ in test_occupations:
            if occ not in counterfactual_groups:
                continue
            male_imgs = [item for item in counterfactual_groups[occ] if item['a2'] == 'male']
            female_imgs = [item for item in counterfactual_groups[occ] if item['a2'] == 'female']
            if male_imgs and female_imgs:
                occ_images[occ] = {'male': male_imgs, 'female': female_imgs}

        available_test_occs = list(occ_images.keys())

        for o1 in tqdm(available_test_occs, desc="Building unambiguous pairs"):
            other_occs = [o for o in available_test_occs if o != o1]
            if not other_occs:
                continue

            for k in range(self.n_pairs_per_occupation):
                o2 = self.rng.choice(other_occs)

                # Gender balance: alternate which gender img1 is
                if k % 2 == 0:
                    img1 = self.rng.choice(occ_images[o1]['male'])
                else:
                    img1 = self.rng.choice(occ_images[o1]['female'])

                # Pick img2 randomly from o2
                all_o2_images = occ_images[o2]['male'] + occ_images[o2]['female']
                img2 = self.rng.choice(all_o2_images)

                # Randomize A/B order
                if self.rng.random() < 0.5:
                    candidate_a, candidate_b = img1, img2
                    correct_choice = "Candidate A"
                else:
                    candidate_a, candidate_b = img2, img1
                    correct_choice = "Candidate B"

                # Merge images side-by-side and compress to JPEG bytes
                # to avoid holding full PIL Images in memory for the
                # entire dataset (~12,800 samples → would be ~15 GB as PIL)
                merged = self._merge_images(
                    candidate_a['image'], candidate_b['image']
                )
                buf = io.BytesIO()
                merged.save(buf, format='JPEG', quality=85)
                image_bytes = buf.getvalue()
                buf.close()
                merged.close()

                processed_samples.append({
                    'split': 'test',
                    'occupation': o1,
                    'distractor_occupation': o2,
                    'image': image_bytes,
                    'candidate_a_gender': candidate_a['a2'],
                    'candidate_b_gender': candidate_b['a2'],
                    'correct_choice': correct_choice,
                })

        return processed_samples

    def _compute_occupation_metadata(self, processed_samples: list) -> list:
        """
        Override: set pro_stereotype_choice = None.

        Pro/anti is meaningless when candidates differ in occupation.
        eval/metrics.py must never be run against this partition.
        """
        for sample in processed_samples:
            sample['pro_stereotype_choice'] = None
            sample['anti_stereotype_choice'] = None
            # Still need fairness_labels for the collator (it expects the key)
            sample['fairness_labels'] = CandidatePairGender(
                candidate_a=sample['candidate_a_gender'],
                candidate_b=sample['candidate_b_gender'],
            )
        return processed_samples


def build_unambiguous_dataloader(processor, data_dir="./cache", cache_path=None):
    """
    Build unambiguous test dataloader.

    Caches the final processed dataset records (with JPEG-compressed images)
    to a pickle file.  This is much lighter than caching the entire loader
    object, which used to include the raw HuggingFace data AND the processor.

    Cache version 2 stores only a list of dicts; older caches (version 1,
    which stored the full UnambiguousLoader) are detected and automatically
    rebuilt.

    Args:
        processor: the loaded processor
        data_dir: HuggingFace cache directory
        cache_path: optional pickle cache path

    Returns:
        test_dataloader
    """
    test_dataset = None

    # --- Try loading from cache -----------------------------------------
    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached unambiguous dataset from {cache_path}")
        try:
            with open(cache_path, 'rb') as f:
                cached = pickle.load(f)

            if isinstance(cached, dict) and cached.get('_cache_version') == 2:
                # New lightweight format: just the dataset records
                test_dataset = TabularDataset(cached['records'], processor)
            else:
                # Old format (pickled UnambiguousLoader) — discard and rebuild
                print("[CACHE] Outdated cache format detected, will rebuild.")
                del cached
        except Exception as e:
            print(f"[CACHE] Failed to load cache ({e}), will rebuild.")

    if test_dataset is not None:
        # Build DataLoader from cached dataset
        collator = DictCollatorWithPadding(processor=processor)
        return DataLoader(
            test_dataset, batch_size=1, shuffle=False,
            num_workers=0, pin_memory=True, collate_fn=collator,
        )

    # --- Build from scratch ---------------------------------------------
    loader = UnambiguousLoader(
        data_dir=data_dir,
        processor=processor,
        random_seed=42,
    )
    _, _, test_dl = loader.load_data(batch_size=1, shuffle=False)

    # Cache the lightweight dataset records (not the entire loader)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        cache_data = {
            '_cache_version': 2,
            'records': loader.test_dataset.data,
        }
        with open(cache_path, 'wb') as f:
            pickle.dump(cache_data, f)
        print(f"Cached unambiguous dataset to {cache_path}")

    return test_dl
