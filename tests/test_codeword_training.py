"""Tests for codeword training contracts and cumulative lineage guards."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import inspect
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path


_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_module(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, relative_path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


if "helpers" not in sys.modules:
    package = types.ModuleType("helpers")
    package.__path__ = [os.path.join(_ROOT, "helpers")]
    sys.modules["helpers"] = package
_protocol = _load_module("helpers.codeword_protocol", "helpers/codeword_protocol.py")
_training = _load_module("helpers.codeword_training", "helpers/codeword_training.py")

L = _protocol.L
Q = _protocol.Q
build_manifest = _protocol.build_manifest
assert_training_roots_only = _training.assert_training_roots_only
make_fixed_budget_schedule = _training.make_fixed_budget_schedule
make_uniform_replay_schedule = _training.make_uniform_replay_schedule
infer_samples_per_position = _training.infer_samples_per_position
margin_metadata = _training.margin_metadata
read_codeword_training_contract = _training.read_codeword_training_contract
validate_stage_lineage = _training.validate_stage_lineage
validate_uniform_schedule_samples = _training.validate_uniform_schedule_samples
validate_stage_lineage = _training.validate_stage_lineage


class TestCodewordTrainingContract(unittest.TestCase):
    def _write_k1_train_tree(self, temporary: str, samples_per_position: int = 50) -> tuple[dict, Path]:
        root = Path(temporary) / "train"
        manifest = build_manifest(1, 0, "base-hash", min_distance=0, seed=9)
        entry = next(item for item in manifest["entries"] if item["identity"] == "id_0")
        identity_root = root / entry["directory"]
        pictures = identity_root / "pics"
        pictures.mkdir(parents=True)
        labels = []
        for position, symbol in enumerate(entry["codeword"]):
            for sample in range(samples_per_position):
                (pictures / ("pos_%02d_sample_%03d.png" % (position, sample))).write_bytes(b"fixture")
                labels.append(str(symbol))
        (identity_root / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
        manifest_path = root / "codeword_manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return manifest, root

    def test_labels_match_manifest_order_and_all_positions_are_covered(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest, root = self._write_k1_train_tree(temporary)
            contract = read_codeword_training_contract(str(root / "codeword_manifest.json"), str(root))
            expected = [symbol for symbol in contract["codeword"] for _ in range(50)]
            self.assertEqual(contract["labels"], expected)
            self.assertEqual(len(contract["position_indices"]), L)
            self.assertTrue(all(len(indices) == 50 for indices in contract["position_indices"]))
            self.assertTrue(all(0 <= label < Q for label in contract["labels"]))
            self.assertEqual(manifest["q"], Q)

    def test_fixed_budget_is_exact_and_balanced_across_positions(self):
        positions = [list(range(position * 50, (position + 1) * 50)) for position in range(L)]
        schedule, quotas = make_fixed_budget_schedule(positions, wm_budget=1000, epoch_seed=42)
        self.assertEqual(len(schedule), 1000)
        self.assertEqual(sum(quotas), 1000)
        self.assertEqual(set(quotas), {62, 63})
        counts = [sum(index in position for index in schedule) for position in positions]
        self.assertEqual(counts, quotas)

    def test_uniform_replay_preserves_total_budget_and_rotates_identity_remainder(self):
        positions = {
            "id_%d" % identity: [
                list(range(identity * 3200 + position * 200,
                          identity * 3200 + position * 200 + 200))
                for position in range(L)
            ] for identity in range(3)
        }
        schedules = []
        for epoch in range(3):
            schedule, stats = make_uniform_replay_schedule(
                positions, ["id_0", "id_1", "id_2"], 1000, epoch
            )
            self.assertEqual(len(schedule), 1000)
            self.assertEqual(sum(stats["identity_budget_quotas"].values()), 1000)
            self.assertLessEqual(
                max(stats["identity_budget_quotas"].values()) -
                min(stats["identity_budget_quotas"].values()), 1
            )
            for identity, position_quotas in stats["identity_position_quotas"].items():
                self.assertEqual(sum(position_quotas), stats["identity_budget_quotas"][identity])
                self.assertLessEqual(max(position_quotas) - min(position_quotas), 1)
                self.assertEqual(
                    sum(item[0] == identity for item in schedule),
                    stats["identity_budget_quotas"][identity],
                )
            schedules.append(stats["identity_budget_quotas"])
        self.assertEqual(
            [max(quotas, key=quotas.get) for quotas in schedules],
            ["id_0", "id_1", "id_2"],
        )
        for prefix in (["id_0"], ["id_0", "id_1"], ["id_0", "id_1", "id_2"]):
            schedule, stats = make_uniform_replay_schedule(
                positions, prefix, 1000, 13
            )
            self.assertEqual(len(schedule), 1000)
            self.assertEqual(sum(stats["identity_budget_quotas"].values()), 1000)
            for start in range(0, 1000, 100):
                batch = schedule[start:start + 100]
                counts = [sum(item[0] == identity for item in batch) for identity in prefix]
                self.assertLessEqual(max(counts) - min(counts), 1)

    def test_uniform_replay_supports_single_identity_and_50_position_contract(self):
        positions = {"id_0": [list(range(position * 50, position * 50 + 50))
                               for position in range(L)]}
        schedule, stats = make_uniform_replay_schedule(
            positions, ["id_0"], 1000, 42
        )
        self.assertEqual(len(schedule), 1000)
        self.assertEqual(stats["identity_budget_quotas"], {"id_0": 1000})
        self.assertEqual(sum(stats["identity_position_quotas"]["id_0"]), 1000)

    def test_uniform_margin_configuration_preserves_budget_and_stage_prefixes(self):
        configuration = margin_metadata(margin_weight=0.5, margin=1.0)
        self.assertTrue(configuration["margin_enabled"])
        positions = {
            "id_%d" % identity: [
                list(range(identity * 3200 + position * 200,
                           identity * 3200 + (position + 1) * 200))
                for position in range(L)
            ] for identity in range(3)
        }
        for prefix in (["id_0"], ["id_0", "id_1"], ["id_0", "id_1", "id_2"]):
            schedule, stats = make_uniform_replay_schedule(
                positions, prefix, wm_budget=1000, epoch_seed=314159
            )
            self.assertEqual(len(schedule), 1000)
            self.assertEqual(sum(stats["identity_budget_quotas"].values()), 1000)
            self.assertEqual({item[0] for item in schedule}, set(prefix))

    def test_margin_metadata_defaults_to_disabled_and_is_serializable(self):
        self.assertEqual(margin_metadata(), {
            "margin_weight": 0.0,
            "margin": 0.0,
            "margin_enabled": False,
        })
        configured = margin_metadata(0.25, 1.5)
        self.assertEqual(configured["margin_weight"], 0.25)
        self.assertEqual(configured["margin"], 1.5)
        self.assertTrue(configured["margin_enabled"])
        self.assertEqual(set(configured), {
            "margin_weight", "margin", "margin_enabled",
        })
        with self.assertRaisesRegex(ValueError, "margin_weight"):
            margin_metadata(-0.1, 1.0)
        with self.assertRaisesRegex(ValueError, "positive"):
            margin_metadata(0.1, 0.0)

    def test_parser_defaults_disable_output_margin_without_runtime_dependencies(self):
        source = Path(_ROOT, "train_codeword.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        parser_function = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "build_parser"
        )
        namespace = {"argparse": argparse}
        exec(
            compile(ast.Module(body=[parser_function], type_ignores=[]),
                    "train_codeword.py", "exec"),
            namespace,
        )
        parsed = namespace["build_parser"]().parse_args([])
        self.assertEqual(parsed.replay_mode, "none")
        self.assertEqual(parsed.margin_weight, 0.0)
        self.assertEqual(parsed.margin, 0.0)

    def test_uniform_stage_one_200_sample_contract_preserves_positions_and_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest, root = self._write_k1_train_tree(temporary, samples_per_position=200)
            contract = read_codeword_training_contract(
                str(root / "codeword_manifest.json"), str(root),
                identity="id_0", samples_per_position=200,
            )
            positions = {"id_0": contract["position_indices"]}
            schedule, stats = make_uniform_replay_schedule(
                positions, ["id_0"], wm_budget=1000, epoch_seed=314159,
            )
            self.assertEqual(len(schedule), 1000)
            self.assertEqual(stats["identity_budget_quotas"], {"id_0": 1000})
            position_counts = [
                sum(item[2] == position for item in schedule)
                for position in range(L)
            ]
            self.assertLessEqual(max(position_counts) - min(position_counts), 1)
            self.assertEqual(
                position_counts, stats["identity_position_quotas"]["id_0"]
            )
            self.assertTrue(all(item[0] == "id_0" for item in schedule))
            self.assertEqual(
                {item[2] for item in schedule[:L]}, set(range(L))
            )
            self.assertTrue(all(
                item[2] == item[1] // 200 for item in schedule
            ))

            samples = [
                (None, contract["labels"][index], index // 200, "id_0")
                for index in range(len(contract["labels"]))
            ]
            validate_uniform_schedule_samples(
                schedule, {"id_0": samples}, {"id_0": contract["codeword"]}
            )
            self.assertTrue(all(
                str(root / "query") not in path and str(root / "decoy") not in path
                for path in contract["ordered_paths"]
            ))

    def test_uniform_schedule_rejects_position_or_label_loader_mismatch(self):
        positions = {"id_0": [list(range(position, position + 1)) for position in range(L)]}
        schedule, _ = make_uniform_replay_schedule(positions, ["id_0"], 16, 0)
        samples = [
            (None, 0, index, "id_0") for index in range(L)
        ]
        with self.assertRaisesRegex(ValueError, "label mismatch"):
            validate_uniform_schedule_samples(
                schedule, {"id_0": samples}, {"id_0": [1] * L}
            )
        samples[0] = (None, 1, 1, "id_0")
        with self.assertRaisesRegex(ValueError, "position mismatch"):
            validate_uniform_schedule_samples(
                schedule, {"id_0": samples}, {"id_0": [0] * L}
            )

    def test_uniform_replay_schedule_only_consumes_active_train_identities(self):
        positions = {
            "id_0": [list(range(position * 200, position * 200 + 200))
                     for position in range(L)],
            "decoy_0": [list(range(10000 + position * 200,
                                    10000 + position * 200 + 200))
                        for position in range(L)],
        }
        schedule, _ = make_uniform_replay_schedule(
            positions, ["id_0"], 1000, 7
        )
        self.assertEqual({item[0] for item in schedule}, {"id_0"})

    def test_bad_label_order_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, root = self._write_k1_train_tree(temporary)
            labels_path = root / "id_0" / "labels.txt"
            labels = labels_path.read_text().split()
            labels[50] = str((int(labels[50]) + 1) % Q)
            labels_path.write_text("\n".join(labels) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_codeword_training_contract(str(root / "codeword_manifest.json"), str(root))

    def test_expected_kind_interface_is_backward_compatible(self):
        signature = inspect.signature(read_codeword_training_contract)
        self.assertIn("expected_kind", signature.parameters)
        with tempfile.TemporaryDirectory() as temporary:
            _, root = self._write_k1_train_tree(temporary)
            contract = read_codeword_training_contract(
                str(root / "codeword_manifest.json"), str(root), expected_kind="legal"
            )
            self.assertEqual(contract["kind"], "legal")
            self.assertEqual(contract["run_type"], "legal")
            # A decoy request must not silently select the legal identity.
            with self.assertRaises(ValueError):
                read_codeword_training_contract(
                    str(root / "codeword_manifest.json"), str(root), expected_kind="decoy"
                )

    def test_infer_samples_per_position_supports_50_and_200(self):
        for samples_per_position in (50, 200):
            with tempfile.TemporaryDirectory() as temporary:
                _, root = self._write_k1_train_tree(temporary, samples_per_position)
                inferred = infer_samples_per_position(
                    str(root / "codeword_manifest.json"), str(root), expected_kind="legal"
                )
                self.assertEqual(inferred, samples_per_position)

    def test_train_resolver_supports_50_and_200_and_rejects_mismatch(self):
        try:
            from train_codeword import resolve_train_samples_per_position
        except Exception as exc:  # pragma: no cover - dependency guard
            self.skipTest(str(exc))

        for samples_per_position in (50, 200):
            with tempfile.TemporaryDirectory() as temporary:
                _, root = self._write_k1_train_tree(temporary, samples_per_position)
                manifest_path = str(root / "codeword_manifest.json")
                self.assertEqual(
                    resolve_train_samples_per_position(
                        manifest_path, str(root), None
                    ),
                    samples_per_position,
                )
                self.assertEqual(
                    resolve_train_samples_per_position(
                        manifest_path, str(root), samples_per_position
                    ),
                    samples_per_position,
                )
                with self.assertRaisesRegex(ValueError, "does not match"):
                    resolve_train_samples_per_position(
                        manifest_path, str(root),
                        200 if samples_per_position == 50 else 50,
                    )

    def test_stage_one_requires_manifest_parent_checkpoint_hash(self):
        manifest = build_manifest(3, 0, "m0-sha256", min_distance=0, seed=4)
        accepted = validate_stage_lineage(
            manifest, "id_0", 1, "m0-sha256", manifest_sha256="manifest-sha256"
        )
        self.assertIsNone(accepted["previous_entry"])
        with self.assertRaises(ValueError):
            validate_stage_lineage(manifest, "id_0", 1, "other-sha256")

    def test_later_stage_requires_exact_predecessor_metadata(self):
        manifest = build_manifest(3, 0, "m0-sha256", min_distance=0, seed=4)
        legal = sorted(
            (entry for entry in manifest["entries"] if entry["kind"] == "legal"),
            key=lambda entry: entry["stage"],
        )
        parent = legal[0]
        metadata = {
            "run_type": "black_box_codeword",
            "stage": 1,
            "identity": "id_0",
            "codeword": parent["codeword"],
            "commitment": parent["commitment"],
            "parent_hash": parent["parent_hash"],
            "manifest_sha256": "manifest-sha256",
        }
        accepted = validate_stage_lineage(
            manifest, "id_1", 2, "m1-sha256", metadata,
            manifest_sha256="manifest-sha256",
        )
        self.assertEqual(accepted["previous_entry"]["identity"], "id_0")
        metadata["commitment"] = "wrong"
        with self.assertRaises(ValueError):
            validate_stage_lineage(
                manifest, "id_1", 2, "m1-sha256", metadata,
                manifest_sha256="manifest-sha256",
            )

    def test_uniform_active_identity_prefix_is_exact_for_stages_one_two_three(self):
        manifest = build_manifest(3, 0, "m0-sha256", min_distance=0, seed=4)
        legal = sorted(
            (entry for entry in manifest["entries"] if entry["kind"] == "legal"),
            key=lambda entry: entry["stage"],
        )
        with tempfile.TemporaryDirectory() as temporary:
            manifest_path = Path(temporary) / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            for stage, entry in enumerate(legal, start=1):
                metadata = None
                base_hash = "m0-sha256"
                if stage > 1:
                    predecessor = legal[stage - 2]
                    metadata = {
                        "run_type": "black_box_codeword",
                        "stage": stage - 1,
                        "identity": predecessor["identity"],
                        "codeword": predecessor["codeword"],
                        "commitment": predecessor["commitment"],
                        "parent_hash": predecessor["parent_hash"],
                        "manifest": str(manifest_path),
                        "manifest_sha256": "manifest-sha256",
                        "replay_mode": "uniform",
                        "replay_used": True,
                        "active_identity_prefix": [
                            item["identity"] for item in legal[:stage - 1]
                        ],
                        "wm_budget": 1000,
                    }
                    base_hash = "stage-%d-sha256" % (stage - 1)
                validate_stage_lineage(
                    manifest,
                    entry["identity"],
                    stage,
                    base_hash,
                    metadata,
                    manifest_path=str(manifest_path),
                    manifest_sha256="manifest-sha256",
                    replay_mode="uniform",
                    active_identity_prefix=[
                        item["identity"] for item in legal[:stage]
                    ],
                )

    def test_uniform_stage_two_rejects_no_replay_or_missing_replay_predecessor(self):
        manifest = build_manifest(2, 0, "m0-sha256", min_distance=0, seed=4)
        parent = next(
            entry for entry in manifest["entries"]
            if entry["kind"] == "legal" and entry["stage"] == 1
        )
        metadata = {
            "run_type": "black_box_codeword",
            "stage": 1,
            "identity": "id_0",
            "codeword": parent["codeword"],
            "commitment": parent["commitment"],
            "parent_hash": parent["parent_hash"],
            "manifest_sha256": "manifest-sha256",
            "active_identity_prefix": ["id_0"],
        }
        with self.assertRaisesRegex(ValueError, "uniform replay predecessor"):
            validate_stage_lineage(
                manifest, "id_1", 2, "m1-sha256", metadata,
                manifest_sha256="manifest-sha256", replay_mode="uniform",
                active_identity_prefix=["id_0", "id_1"],
            )
        metadata["replay_mode"] = "uniform"
        metadata["replay_used"] = True
        accepted = validate_stage_lineage(
            manifest, "id_1", 2, "m1-sha256", metadata,
            manifest_sha256="manifest-sha256", replay_mode="uniform",
            active_identity_prefix=["id_0", "id_1"],
        )
        self.assertEqual(accepted["previous_entry"]["identity"], "id_0")

    def test_later_stage_rejects_predecessor_codeword_and_parent_hash(self):
        manifest = build_manifest(3, 0, "m0-sha256", min_distance=0, seed=4)
        parent = next(
            entry for entry in manifest["entries"]
            if entry["kind"] == "legal" and entry["stage"] == 1
        )
        metadata = {
            "run_type": "black_box_codeword",
            "stage": 1,
            "identity": "id_0",
            "codeword": list(parent["codeword"]),
            "commitment": parent["commitment"],
            "parent_hash": parent["parent_hash"],
            "manifest_sha256": "manifest-sha256",
        }
        metadata["codeword"] = list(metadata["codeword"])
        metadata["codeword"][0] = (metadata["codeword"][0] + 1) % Q
        with self.assertRaisesRegex(ValueError, "codeword"):
            validate_stage_lineage(
                manifest, "id_1", 2, "m1-sha256", metadata,
                manifest_sha256="manifest-sha256",
            )
        metadata["codeword"] = list(parent["codeword"])
        metadata["parent_hash"] = "wrong-parent-hash"
        with self.assertRaisesRegex(ValueError, "parent_hash"):
            validate_stage_lineage(
                manifest, "id_1", 2, "m1-sha256", metadata,
                manifest_sha256="manifest-sha256",
            )

    def test_parent_manifest_path_is_checked_even_when_manifest_sha_is_present(self):
        manifest = build_manifest(2, 0, "m0-sha256", min_distance=0, seed=5)
        parent = next(
            entry for entry in manifest["entries"]
            if entry["kind"] == "legal" and entry["stage"] == 1
        )
        with tempfile.TemporaryDirectory() as temporary:
            manifest_path = Path(temporary) / "manifest.json"
            other_path = Path(temporary) / "other.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            metadata = {
                "run_type": "black_box_codeword",
                "stage": 1,
                "identity": "id_0",
                "codeword": list(parent["codeword"]),
                "commitment": parent["commitment"],
                "parent_hash": parent["parent_hash"],
                "manifest": str(other_path),
                "manifest_sha256": "manifest-sha256",
            }
            with self.assertRaisesRegex(ValueError, "manifest path"):
                validate_stage_lineage(
                    manifest, "id_1", 2, "m1-sha256", metadata,
                    manifest_path=str(manifest_path),
                    manifest_sha256="manifest-sha256",
                )
    def test_legacy_parent_without_manifest_hash_requires_matching_absolute_path(self):
        manifest = build_manifest(2, 0, "m0-sha256", min_distance=0, seed=5)
        parent = next(
            entry for entry in manifest["entries"]
            if entry["kind"] == "legal" and entry["stage"] == 1
        )
        with tempfile.TemporaryDirectory() as temporary:
            manifest_path = Path(temporary) / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            metadata = {
                "run_type": "black_box_codeword",
                "stage": 1,
                "identity": "id_0",
                "codeword": list(parent["codeword"]),
                "commitment": parent["commitment"],
                "parent_hash": parent["parent_hash"],
                "manifest": str(manifest_path.resolve()),
            }
            validate_stage_lineage(
                manifest, "id_1", 2, "m1-sha256", metadata,
                manifest_path=str(manifest_path),
            )
            metadata["manifest"] = str(Path(temporary) / "other.json")
            with self.assertRaisesRegex(ValueError, "manifest path"):
                validate_stage_lineage(
                    manifest, "id_1", 2, "m1-sha256", metadata,
                    manifest_path=str(manifest_path),
                )

    def test_later_stage_rejects_skipped_or_wrong_identity(self):
        manifest = build_manifest(3, 0, "m0-sha256", min_distance=0, seed=4)
        parent = next(
            entry for entry in manifest["entries"]
            if entry["kind"] == "legal" and entry["stage"] == 1
        )
        skipped_parent = {
            "run_type": "black_box_codeword",
            "stage": 0,
            "identity": "id_0",
            "codeword": list(parent["codeword"]),
            "commitment": parent["commitment"],
            "parent_hash": parent["parent_hash"],
            "manifest_sha256": "manifest-sha256",
        }
        with self.assertRaisesRegex(ValueError, "immediately precede"):
            validate_stage_lineage(
                manifest, "id_1", 2, "m1-sha256", skipped_parent,
                manifest_sha256="manifest-sha256",
            )
        with self.assertRaises(ValueError):
            validate_stage_lineage(manifest, "id_2", 2, "m1-sha256", {})

    def test_query_and_decoy_are_not_training_paths(self):
        roots = assert_training_roots_only("train", "query", "decoy")
        self.assertTrue(roots["train_root"].endswith("train"))
        with self.assertRaises(ValueError):
            assert_training_roots_only("train", "train", "decoy")


try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:  # pragma: no cover - environment dependent
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch not available")
class TestCodewordTrainingTorchContracts(unittest.TestCase):
    def test_train_parser_defaults_to_no_replay(self):
        from train_codeword import build_parser

        parsed = build_parser().parse_args([])
        self.assertEqual(parsed.replay_mode, "none")
        self.assertEqual(parsed.wm_budget, 1000)
        self.assertEqual(parsed.margin_weight, 0.0)
        self.assertEqual(parsed.margin, 0.0)

    def test_watermark_margin_loss_raises_target_logit_and_suppresses_non_target_logit(self):
        from helpers.codeword_training import watermark_margin_loss

        logits = torch.tensor([[3.0, 1.0, 0.0], [1.0, 4.0, 3.0]], requires_grad=True)
        targets = torch.tensor([0, 1])
        loss = watermark_margin_loss(logits, targets, margin=3.0)
        self.assertAlmostEqual(loss.item(), 1.5)
        loss.backward()
        self.assertLess(logits.grad[0, 0].item(), 0.0)
        self.assertGreater(logits.grad[0, 1].item(), 0.0)
        self.assertLess(logits.grad[1, 1].item(), 0.0)
        self.assertGreater(logits.grad[1, 2].item(), 0.0)

    def test_train_parser_exposes_lineage_only_preflight(self):
        from train_codeword import build_parser

        parsed = build_parser().parse_args(["--verify-lineage-only"])
        self.assertTrue(parsed.verify_lineage_only)
        self.assertIsNone(parsed.samples_per_position)

    def test_freeze_bn_stats_preserves_running_buffers_for_watermark_forward(self):
        from train_codeword import watermark_forward

        model = nn.Sequential(nn.BatchNorm1d(3))
        model.train()
        before_mean = model[0].running_mean.detach().clone()
        before_var = model[0].running_var.detach().clone()
        watermark_forward(model, torch.randn(8, 3))
        self.assertTrue(torch.equal(model[0].running_mean, before_mean))
        self.assertTrue(torch.equal(model[0].running_var, before_var))
        self.assertTrue(model[0].training)

    def test_checkpoint_can_be_loaded_by_eval_codeword(self):
        from eval_codeword import _load_model

        model = nn.Sequential(nn.Linear(3, 10))
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = os.path.join(temporary, "model.t7")
            torch.save({"net": model, "run_type": "black_box_codeword"}, checkpoint)
            loaded = _load_model(checkpoint, "cpu")
            self.assertIsInstance(loaded, nn.Module)
            self.assertEqual(loaded(torch.zeros(1, 3)).shape[-1], 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
