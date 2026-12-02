"""Prepare/run/evaluate exactly two conditional stage-3 branches. No action on import."""
from __future__ import annotations
import argparse
from collections import defaultdict
import contextlib
import io
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys

import diagnose_fixed_codeword_models as d
from paired_ablation_core import *
from paired_recovery import recovery_preflight, initial_compatible, RECOVERY_VERSION


def source_record():
    root = Path(__file__).resolve().parent
    record = read_json(root / "ABLATION_BUNDLE.json")
    for name, expected in record["file_sha256"].items():
        require(file_sha(d.contained(root, name)) == expected, "ablation source changed: " + name)
    return {"version": RECOVERY_VERSION, "manifest_sha256": file_sha(root / "ABLATION_BUNDLE.json"), "files": record["file_sha256"]}


def runtime():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import torchvision
    import numpy as np
    import PIL
    require(torch.cuda.is_available(), "CUDA required; no automatic CPU fallback")
    require(os.environ["CUBLAS_WORKSPACE_CONFIG"] in (":4096:8", ":16:8"), "invalid deterministic CUBLAS configuration")
    random.seed(314159)
    np.random.seed(314159)
    torch.manual_seed(314159)
    torch.cuda.manual_seed_all(314159)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torchvision.set_image_backend("PIL")
    info = dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
                numpy=np.__version__, pillow=PIL.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0),
                gpu_capability=list(torch.cuda.get_device_capability(0)),
                cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"], deterministic_algorithms=True,
                cudnn_benchmark=False, tf32=False, workers=4, data_rng="dedicated per-epoch DataLoader generator; seeded workers",
                bitwise_reproducibility_across_hardware_versions_claimed=False)
    return torch, torchvision, info


def parent_paths(experiment):
    stage = experiment / "stage2"
    checkpoint = d.one_path([p for p in (stage / "checkpoint").iterdir() if p.suffix in (".t7", ".pt", ".pth")], "stage2 parent checkpoint")
    ledger = d.one_path((stage / "ledger").glob("*.jsonl"), "stage2 ledger")
    calibration = d.one_path((stage / "evaluation").glob("*.json"), "historical stage2 calibration record")
    require(file_sha(checkpoint) == PARENT_SHA, "actual parent SHA256 mismatch; stage3 is forbidden")
    require(file_sha(calibration) == CALIBRATION_FILE_SHA, "historical calibration record SHA256 mismatch")
    return checkpoint, ledger, calibration


def load_parent(checkpoint, ledger_path, manifest, manifest_path, torch, branch):
    from helpers.codeword_training import validate_stage_lineage
    from helpers.codeword_run_audit import RUNTIME_FILES
    require(file_sha(checkpoint) == PARENT_SHA, "parent hash before deserialization")
    ledger = read_json(ledger_path)
    required_fields(ledger, PARENT_SHARED_FIELDS + ("checkpoint_sha256",), "ledger")
    require(ledger["checkpoint_sha256"] == PARENT_SHA, "parent ledger checkpoint mismatch")
    required_fields(ledger["source_provenance"], ("runtime_sha256",), "ledger source_provenance")
    required_fields(ledger["source_provenance"]["runtime_sha256"], RUNTIME_FILES, "ledger runtime_sha256")
    for name in RUNTIME_FILES:
        require(file_sha(Path(__file__).parent / name) == ledger["source_provenance"]["runtime_sha256"][name], "historical runtime source mismatch: " + name)
    metadata = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    require(isinstance(metadata, dict) and isinstance(metadata.get("net"), torch.nn.Module), "invalid parent format")
    evidence = validate_parent_records(metadata, ledger, manifest)
    transition = validate_transition(branch, PARENT_SHA, metadata, validate_stage_lineage, manifest, manifest_path)
    transition["parent_record_evidence"] = evidence
    model = metadata["net"]
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    return model, metadata, transition


def preflight(args):
    project = Path(args.project_root).resolve()
    experiment = d.locate_experiment(project, args.experiment_root)
    require(Path(args.pair_root).resolve().is_relative_to(project / "runs"), "pair root must be a new directory under this WatermarkNN project's runs")
    out = d.reserve_output(args.pair_root, [experiment, project / "data", project / "checkpoint", Path(__file__).parent])
    try:
        source = source_record()
        torch, torchvision, environment = runtime()
        from PIL import Image
        from helpers.codeword_loader import get_codeword_loader
        from eval_codeword import validate_clean_cifar10_paths, _validate_cifar10_md5
        manifest_path = project / "data/codeword_k3_s314159_train_v2/codeword_manifest.json"
        require(file_sha(manifest_path) == MANIFEST_SHA, "manifest SHA256 mismatch")
        manifest = read_json(manifest_path)
        d.load_protocol().validate_manifest(manifest)
        checkpoint, ledger, calibration_path = parent_paths(experiment)
        model, _, transition_a = load_parent(checkpoint, ledger, manifest, manifest_path, torch, "A")
        _, _, transition_b = load_parent(checkpoint, ledger, manifest, manifest_path, torch, "B")
        calibration = read_json(calibration_path)["threshold"]
        require(calibration["threshold"] == 14 and calibration["threshold_comparator"] == "strict_lt" and calibration["calibration_source"] == "M0_decoy_only", "fixed historical threshold mismatch")
        loaders = {(split, identity): get_codeword_loader(str(project / "data" / ("codeword_k3_s314159_%s_v2" % split) / identity), 100)
                   for split in ("train", "query") for identity in ACTIVE}
        samples, data_report, watched = d.audit_data(project, manifest, loaders, Image)
        write_json(out / "data_audit.json", data_report)
        with (out / "sample_inventory.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for sample in samples:
                f.write(canonical(sample) + "\n")
        require(data_report["file_integrity_passed"] and data_report["labels_and_marker_rules_passed"], "existing train/query integrity or semantic audit failed")
        watched.update({r["path"]: r["file_sha256"] for r in samples})
        clean = project / "data/cifar-10-python/cifar-10-python"
        validate_clean_cifar10_paths(str(clean), str(clean))
        _validate_cifar10_md5(str(clean), str(clean))
        from torchvision.datasets.utils import check_integrity
        c = torchvision.datasets.CIFAR10
        require(check_integrity(str(clean / c.base_folder / c.meta["filename"]), c.meta["md5"]), "CIFAR metadata MD5 mismatch")
        for name, _ in c.train_list + c.test_list + [(c.meta["filename"], c.meta["md5"])]:
            p = clean / c.base_folder / name
            watched[str(p)] = file_sha(p)
        for p in (checkpoint, ledger, calibration_path):
            watched[str(p.resolve())] = file_sha(p)
        write_json(out / "input_hashes.json", watched)
        record = dict(project_root=str(project), experiment_root=str(experiment), checkpoint=str(checkpoint), ledger=str(ledger),
                      manifest=str(manifest_path), cifar_root=str(clean), parent_sha256=PARENT_SHA,
                      parent_state_sha256=d.state_sha(model), calibration=calibration, calibration_file=str(calibration_path),
                      source=source, runtime=environment, common_config=COMMON, common_config_sha256=object_sha(COMMON),
                      branch_configs={b: branch_config(b) for b in ("A", "B")}, transitions={"A": transition_a, "B": transition_b},
                      scope=SCOPE, inference_executed=False,
                      planned_pair_budget=dict(clean_presentations=12000000, wm_presentations=240000, optimizer_steps=120000,
                                               evaluation_image_forwards=58400))
        write_json(out / "preflight.json", record)
        d.verify_unchanged(watched)
        require(source_record() == source, "source changed during preflight")
        complete_directory(out, "preflight_complete.json")
        print("Preflight passed, no forwards/updates. " + str(out), flush=True)
    except Exception as exc:
        write_json(out / "preflight_failure.json", dict(error=repr(exc), passed=False))
        raise


def load_preflight(pair):
    require((pair / "preflight_complete.json").is_file(),
            "Existing output directory has no successful preflight_complete.json: %s. "
            "Preflight failed or is incomplete; no training will start. Preserve this directory "
            "(including any v1 failure); run v2 preflight with a NEW --pair-root. "
            "Nothing is automatically deleted, overwritten or retried." % pair)
    verify_completion(pair, "preflight_complete.json")
    record = read_json(pair / "preflight.json")
    recovery_preflight(pair, record, source_record())
    require(record["common_config"] == COMMON, "preflight configuration mismatch")
    actual = parent_paths(Path(record["experiment_root"]))
    require(str(actual[0]) == record["checkpoint"] and str(actual[1]) == record["ledger"], "parent selection changed since preflight")
    d.verify_unchanged(read_json(pair / "input_hashes.json"))
    return record


class IndexedDataset:
    def __init__(self, dataset):
        self.dataset = dataset
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, index):
        inputs, target = self.dataset[index]
        return inputs, target, index


def seed_worker(worker_id):
    import torch
    import numpy as np
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


class IndexedLoader:
    def __init__(self, loader):
        self.loader = loader
        self.current_indices = None
    def __len__(self):
        return len(self.loader)
    def __iter__(self):
        for inputs, targets, indices in self.loader:
            self.current_indices = indices.tolist()
            yield inputs, targets


def make_clean_loader(dataset, epoch, torch):
    # Separate from global/model RNG; torchvision transforms run in freshly seeded workers.
    generator = torch.Generator().manual_seed(314159 + 300000 + epoch)
    return IndexedLoader(torch.utils.data.DataLoader(IndexedDataset(dataset), batch_size=100,
                         shuffle=True, num_workers=4, generator=generator, worker_init_fn=seed_worker,
                         persistent_workers=False, drop_last=False))


def train(args):
    require(args.branch == "B", "Recovery may train only a NEW B; never retrain A")
    pair = Path(args.pair_root).resolve()
    p = load_preflight(pair)
    run_source = source_record()
    out = pair / args.branch
    out.mkdir(exist_ok=False)
    try:
        torch, torchvision, environment = runtime()
        require(environment == p["runtime"], "runtime differs from pair preflight")
        config = branch_config(args.branch)
        from helpers.codeword_training import read_codeword_training_contract, make_uniform_replay_schedule
        from helpers.codeword_loader import get_codeword_loader
        from helpers.loaders import _getdatatransformsdb
        from train_codeword import preload_identity_codeword_samples
        from paired_epoch import train_mixed_fixed_budget_epoch_uniform
        manifest = read_json(p["manifest"])
        model, _, transition = load_parent(Path(p["checkpoint"]), Path(p["ledger"]), manifest, Path(p["manifest"]), torch, args.branch)
        model.to("cuda").requires_grad_(True)
        optimizer = torch.optim.SGD(model.parameters(), lr=.0001, momentum=.9, weight_decay=.0005)
        require(not optimizer.state, "stage boundary optimizer must start empty")
        train_root = Path(p["project_root"]) / "data/codeword_k3_s314159_train_v2"
        contracts = {i: read_codeword_training_contract(p["manifest"], str(train_root), i, 200) for i in ACTIVE}
        wm = {i: preload_identity_codeword_samples(get_codeword_loader(contracts[i]["identity_root"], 100), contracts[i], i) for i in ACTIVE}
        positions = {i: contracts[i]["position_indices"] for i in ACTIVE}
        words = {i: contracts[i]["codeword"] for i in ACTIVE}
        transform, _ = _getdatatransformsdb("cifar10")
        dataset = torchvision.datasets.CIFAR10(root=p["cifar_root"], train=True, download=False, transform=transform)
        require(len(dataset) == 50000, "CIFAR training size mismatch")
        initial = dict(parent_sha256=PARENT_SHA, model_state_sha256=d.state_sha(model),
                       optimizer_state=optimizer.state_dict(), optimizer_state_sha256=object_sha(optimizer.state_dict()),
                       cpu_rng_sha256=tensor_sha(torch.get_rng_state()), cuda_rng_sha256=[tensor_sha(v) for v in torch.cuda.get_rng_state_all()],
                       common_config_sha256=object_sha(COMMON), source=run_source, runtime=environment)
        require(initial["model_state_sha256"] == p["parent_state_sha256"], "initial model state mismatch")
        peer = pair / ("B" if args.branch == "A" else "A")
        reference_path = None
        if peer.exists():
            verify_completion(peer, "training_complete.json")
            initial_compatible(read_json(peer / "initial_state.json"), initial)
            reference_path = peer / "training_trace.jsonl"
        write_json(out / "initial_state.json", initial)
        write_json(out / "config.json", {"config": config, "sha256": object_sha(config), "transition": transition, "scope": SCOPE})
        criterion = torch.nn.CrossEntropyLoss()
        epochs = []
        with contextlib.ExitStack() as stack:
            trace = stack.enter_context((out / "training_trace.jsonl").open("x", encoding="utf-8", newline="\n"))
            reference = stack.enter_context(reference_path.open(encoding="utf-8")) if reference_path else None
            log = stack.enter_context((out / "epochs.jsonl").open("x", encoding="utf-8", newline="\n"))
            observer = StepObserver(trace, reference)
            for epoch in range(120):
                epoch_seed = 314159 + 300000 + epoch
                # Dedicated generator/worker RNGs cannot be advanced by the model or margin computation.
                loader = make_clean_loader(dataset, epoch, torch)
                schedule, quotas = make_uniform_replay_schedule(positions, ACTIVE, 1000, epoch_seed)
                observer.start_epoch(epoch, loader, schedule)
                stats = train_mixed_fixed_budget_epoch_uniform(model, loader, wm, positions, ACTIVE, words,
                            optimizer, criterion, "cuda", 1000, epoch_seed,
                            margin_weight=config["margin_weight"], margin=1.0, observer=observer)
                validate_epoch(stats, epoch, config, quotas)
                require(all(g["lr"] == .0001 for g in optimizer.param_groups), "learning rate changed")
                require(all(bool(torch.isfinite(t).all().item()) for t in model.state_dict().values()), "nonfinite model state")
                stats.update(epoch=epoch, actual_lr=.0001, finite_losses=True, pairing=observer.finish_epoch())
                epochs.append(stats)
                log.write(canonical(stats) + "\n")
                log.flush()
            actual_budget = observer.finish()
        write_json(out / "presentation_counts.json", observer.coverage)
        ledger = {"config": config, "config_sha256": object_sha(config), "actual_budget": actual_budget,
                  "epoch_records": epochs, "source": run_source, "parent_sha256": PARENT_SHA,
                  "transition": transition, "training_trace_sha256": file_sha(out / "training_trace.jsonl"),
                  "reference_trace_checked_before_updates": reference_path is not None,
                  "pair_status": "matched_existing_peer" if reference_path else "awaiting_independent_peer",
                  "scope": SCOPE}
        checkpoint = out / "final.t7"
        # A fresh branch directory and exclusive file creation prevent replacing a historical model.
        with checkpoint.open("xb") as f:
            torch.save({"net": model.cpu(), "stage": 3, "identity": "id_2", "ablation_id": VERSION,
                        "branch": args.branch, "base_checkpoint_sha256": PARENT_SHA, "manifest_sha256": MANIFEST_SHA,
                        "config": config, "ledger": ledger}, f)
        ledger["checkpoint_sha256"] = file_sha(checkpoint)
        write_json(out / "ledger.json", ledger)
        d.verify_unchanged(read_json(pair / "input_hashes.json"))
        require(source_record() == run_source, "source changed during training")
        complete_directory(out, "training_complete.json", {"actual_budget": actual_budget})
    except Exception as exc:
        write_json(out / "training_failure.json", {"passed": False, "error": repr(exc), "do_not_auto_retry": True})
        raise


def evaluate(args):
    require(args.branch == "B", "Recovery evaluates only new B; preserve A evaluation")
    pair = Path(args.pair_root).resolve()
    p = load_preflight(pair)
    run_source = source_record()
    branch = pair / args.branch
    verify_completion(branch, "training_complete.json")
    out = branch / "evaluation"
    out.mkdir(exist_ok=False)
    try:
        torch, torchvision, environment = runtime()
        require(environment == p["runtime"], "evaluation runtime differs from pair")
        from PIL import Image
        from helpers.codeword_loader import get_codeword_loader
        from helpers.loaders import _getdatatransformsdb
        from eval_codeword import _candidate_result, _observed_codeword_from_predictions
        checkpoint = branch / "final.t7"
        ledger = read_json(branch / "ledger.json")
        require(file_sha(checkpoint) == ledger["checkpoint_sha256"], "new branch model hash mismatch")
        raw = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        require(raw["base_checkpoint_sha256"] == PARENT_SHA and raw["config"] == branch_config(args.branch), "wrong ablation checkpoint")
        model = raw["net"].to("cuda").eval().requires_grad_(False)
        before = d.state_sha(model)
        coverage = read_json(branch / "presentation_counts.json")
        manifest = read_json(p["manifest"])
        legal = sorted([e for e in manifest["entries"] if e["kind"] == "legal"], key=lambda e: e["stage"])
        inventory = [json.loads(line) for line in (pair / "sample_inventory.jsonl").read_text(encoding="utf-8").splitlines()]
        by_path = {r["path"]: r for r in inventory}
        def guarded_loader(path):
            data = Path(path).read_bytes()
            require(d.digest_bytes(data) == by_path[str(Path(path).resolve())]["file_sha256"], "evaluation image changed")
            with Image.open(io.BytesIO(data)) as im:
                return im.convert("RGB")
        positions, identities, input_records = [], [], []
        inference_count = 0
        with (out / "samples.jsonl").open("x", encoding="utf-8", newline="\n") as samples_file:
            for split in ("train", "query"):
                for entry in legal:
                    identity = entry["identity"]
                    planned = [r for r in inventory if r["split"] == split and r["identity"] == identity]
                    loader = get_codeword_loader(str(Path(p["project_root"]) / "data" / ("codeword_k3_s314159_%s_v2" % split) / identity), 100)
                    loader.dataset.loader = guarded_loader
                    rows, index = [], 0
                    for inputs, labels in loader:
                        batch = planned[index:index + len(labels)]
                        require(labels.tolist() == [r["target_label"] for r in batch], "evaluation label mismatch")
                        input_records.append(dict(split=split, identity=identity, start=index,
                                                  file_ids=[r["file_id"] for r in batch], labels=labels.tolist(), tensor_sha256=tensor_sha(inputs)))
                        with torch.inference_mode():
                            logits = model(inputs.to("cuda")).cpu().tolist()
                        for sample, scores in zip(batch, logits):
                            row = {key: sample[key] for key in ("file_id", "file_sha256", "identity", "position", "split", "target_label")}
                            metric = d.logit_metrics(scores, sample["target_label"], sample["target_label"])
                            metric.pop("target_minus_id2_symbol")
                            row.update(metric, presentation_count=coverage[identity][index] if split == "train" else 0)
                            samples_file.write(canonical(row) + "\n")
                            rows.append(row)
                            index += 1
                            inference_count += 1
                    require(index == 3200, "identity evaluation count mismatch")
                    predictions = [r["prediction"] for r in rows]
                    candidate = _candidate_result(_observed_codeword_from_predictions(predictions, 16), entry, legal,
                                 p["calibration"], predictions, ACTIVE, true_identity=identity)
                    candidate.update(split=split, image_accuracy=sum(r["correct"] for r in rows) / len(rows),
                                     target_gap=d.distribution([r["target_minus_max_nontarget"] for r in rows]),
                                     pool_presentation_metrics=coverage_metrics(rows) if split == "train" else None)
                    identities.append(candidate)
                    for pos in range(1, 17):
                        group = rows[(pos - 1) * 200:pos * 200]
                        votes = Counter(r["prediction"] for r in group)
                        positions.append(dict(split=split, identity=identity, position=pos, target=entry["codeword"][pos-1],
                             focus=(identity, pos) in d.FOCUS, sample_count=200,
                             accuracy=sum(r["correct"] for r in group)/200,
                             votes={str(i): votes[i] for i in range(10)}, recovered_symbol=candidate["observed_codeword"][pos-1],
                             target_gap=d.distribution([r["target_minus_max_nontarget"] for r in group]),
                             pool_presentation_metrics=coverage_metrics(group) if split == "train" else None))
        _, clean_transform = _getdatatransformsdb("cifar10")
        clean_set = torchvision.datasets.CIFAR10(root=p["cifar_root"], train=False, download=False, transform=clean_transform)
        require(len(clean_set) == 10000, "CIFAR test size mismatch")
        clean_loader = torch.utils.data.DataLoader(clean_set, batch_size=100, shuffle=False, num_workers=0)
        correct = total = 0
        with (out / "clean_predictions.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for inputs, targets in clean_loader:
                input_records.append(dict(split="clean_test", start=total, labels=targets.tolist(), tensor_sha256=tensor_sha(inputs)))
                with torch.inference_mode():
                    logits = model(inputs.to("cuda"))
                    require(bool(torch.isfinite(logits).all().item()), "nonfinite clean logits")
                    predictions = logits.argmax(1).cpu().tolist()
                for target, prediction in zip(targets.tolist(), predictions):
                    f.write(canonical(dict(index=total, target=target, prediction=prediction)) + "\n")
                    correct += int(target == prediction)
                    total += 1
        require(inference_count == 19200 and total == 10000, "evaluation forward count mismatch")
        require(d.state_sha(model) == before, "evaluation modified model parameters/BN buffers")
        d.verify_unchanged(read_json(pair / "input_hashes.json"))
        require(source_record() == run_source, "evaluation source changed")
        write_json(out / "input_trace.json", input_records)
        result = dict(branch=args.branch, identities=identities, positions=positions, clean_accuracy=correct/total,
                      checkpoint_sha256=file_sha(checkpoint), source=run_source, config_sha256=object_sha(branch_config(args.branch)),
                      evaluation_image_forwards=29200, codeword_image_forwards=19200, clean_image_forwards=10000,
                      model_state_sha256=before, model_state_unchanged=True, scope=SCOPE, calibration=p["calibration"])
        write_json(out / "result.json", result)
        d.write_csv(out / "positions.csv", [{**{k:r[k] for k in ("split","identity","position","target","focus","accuracy","recovered_symbol")},
                                              "target_gap_mean":r["target_gap"]["mean"], "votes":canonical(r["votes"]),
                                              "presentation_metrics":canonical(r["pool_presentation_metrics"])} for r in positions])
        complete_directory(out, "evaluation_complete.json", {"evaluation_image_forwards":29200})
    except Exception as exc:
        write_json(out / "evaluation_failure.json", {"passed":False,"error":repr(exc),"do_not_retrain":True})
        raise


def compare(args):
    pair = Path(args.pair_root).resolve()
    p = load_preflight(pair)
    run_source = source_record()
    for branch in ("A", "B"):
        verify_completion(pair / branch, "training_complete.json")
        verify_completion(pair / branch / "evaluation", "evaluation_complete.json")
    out = pair / "comparison"
    out.mkdir(exist_ok=False)
    try:
        a, b = [pair / branch for branch in ("A", "B")]
        initial_compatible(read_json(a / "initial_state.json"), read_json(b / "initial_state.json"))
        require(file_sha(a / "training_trace.jsonl") == file_sha(b / "training_trace.jsonl"), "actual training indices/augmentation/watermark/steps differ; NOT A VALID PAIR")
        require(read_json(a / "presentation_counts.json") == read_json(b / "presentation_counts.json"), "presentation counts differ")
        require(file_sha(a / "evaluation/input_trace.json") == file_sha(b / "evaluation/input_trace.json"), "evaluation inputs/preprocessing differ")
        transitions = defaultdict(lambda: {"n":0,"correct_to_wrong":0,"wrong_to_correct":0})
        with (a/"evaluation/samples.jsonl").open(encoding="utf-8") as fa, (b/"evaluation/samples.jsonl").open(encoding="utf-8") as fb, (out/"paired_samples.jsonl").open("x",encoding="utf-8",newline="\n") as dest:
            count = 0
            for la in fa:
                lb = fb.readline()
                require(bool(lb), "B sample results ended early")
                ra, rb = json.loads(la), json.loads(lb)
                for key in ("file_id","file_sha256","target_label","presentation_count"):
                    require(ra[key] == rb[key], "paired evaluation sample mismatch: "+key)
                change = dict(file_id=ra["file_id"],identity=ra["identity"],position=ra["position"],split=ra["split"],
                              A_correct=ra["correct"],B_correct=rb["correct"],
                              A_to_B_correct_to_wrong=ra["correct"] and not rb["correct"],
                              A_to_B_wrong_to_correct=not ra["correct"] and rb["correct"],
                              B_minus_A_target_gap=rb["target_minus_max_nontarget"]-ra["target_minus_max_nontarget"],
                              stage3_presentation_count=ra["presentation_count"])
                dest.write(canonical(change)+"\n")
                group = transitions[(ra["identity"],ra["position"],ra["split"])]
                group["n"] += 1
                group["correct_to_wrong"] += change["A_to_B_correct_to_wrong"]
                group["wrong_to_correct"] += change["A_to_B_wrong_to_correct"]
                count += 1
            require(count == 19200 and not fb.readline(), "paired evaluation sample count mismatch")
        results = [read_json(root / "evaluation/result.json") for root in (a,b)]
        budgets = [read_json(root / "ledger.json")["actual_budget"] for root in (a,b)]
        require(all(v == dict(optimizer_steps=60000,clean_presentations=6000000,wm_presentations=120000) for v in budgets), "actual pair budget mismatch")
        rows = []
        for ra, rb in zip(results[0]["positions"], results[1]["positions"]):
            require((ra["identity"],ra["position"],ra["split"]) == (rb["identity"],rb["position"],rb["split"]), "evaluation order mismatch")
            transitions_row = transitions[(ra["identity"],ra["position"],ra["split"])]
            require(transitions_row["n"] == 200, "paired position sample count mismatch")
            rows.append(dict(identity=ra["identity"],position=ra["position"],split=ra["split"],focus=ra["focus"],
                             A_accuracy=ra["accuracy"],B_accuracy=rb["accuracy"],delta_accuracy_pp=100*(rb["accuracy"]-ra["accuracy"]),
                             A_target_gap_mean=ra["target_gap"]["mean"],B_target_gap_mean=rb["target_gap"]["mean"],
                             delta_target_gap_mean=rb["target_gap"]["mean"]-ra["target_gap"]["mean"],
                             A_recovered=ra["recovered_symbol"],B_recovered=rb["recovered_symbol"],
                             A_to_B_correct_to_wrong_fraction=transitions_row["correct_to_wrong"]/200,
                             A_to_B_wrong_to_correct_fraction=transitions_row["wrong_to_correct"]/200))
        report = {"pairing_passed":True,"cross_repair_version_pair":True,"sources_byte_identical":False,
                  "A_original_source":read_json(a/"initial_state.json")["source"],"B_repair_source":run_source,
                  "recovery_provenance":read_json(pair/"recovery.json"),"scope":SCOPE,"source":run_source,"common_config_sha256":object_sha(COMMON),
                  "training_trace_sha256":file_sha(a/"training_trace.jsonl"),"initial_state_sha256":file_sha(a/"initial_state.json"),
                  "evaluation_input_trace_sha256":file_sha(a/"evaluation/input_trace.json"),
                  "actual_total_clean_presentations":12000000,"actual_total_wm_presentations":240000,
                  "actual_total_optimizer_steps":120000,"evaluation_image_forwards":58400,
                  "clean_accuracy_A":results[0]["clean_accuracy"],"clean_accuracy_B":results[1]["clean_accuracy"],
                  "positions":rows,"identities":{"A":results[0]["identities"],"B":results[1]["identities"]}}
        write_json(out/"comparison.json",report)
        d.write_csv(out/"all_positions.csv",rows)
        lines = ["# Conditional stage-3 paired ablation across a narrowly audited repair", "",
                 "A retains the original v2 source/metadata. B uses the missing-import repair, restarts from fixed stage2 with a fresh optimizer. Sources are NOT byte-identical. See recovery.json and SOURCE_CHANGES.diff. All non-source initial state and actual training/evaluation input comparisons remain strict.",
                 "Both branches started from the same pinned stage2 model WITH margin-training history. This is not a full-pipeline margin/no-margin comparison.",
                 "Actual clean index order, augmented tensor hashes, watermark references/tensor hashes, initial model/optimizer states and update counts match. Evaluation input traces also match.",
                 "Train uses deterministic evaluation preprocessing, not training-time accuracy. The train pool is not necessarily all presented: see presentation_count and presented/never-presented metrics. Query is the previously used development diagnostic set.",
                 "Single paired result; no statistical significance, complete-method superiority or causal mechanism claim. No region isolation. Cryptographic binding unverified. Logit gaps are raw scores, not calibrated probabilities.", "",
                 "| Identity / position / split | A accuracy | B accuracy | B-A pp | A gap | B gap |", "|---|---:|---:|---:|---:|---:|"]
        for row in rows:
            if row["focus"]:
                lines.append("| %s / %s / %s | %.2f%% | %.2f%% | %+.2f | %.5f | %.5f |" %
                    (row["identity"],row["position"],row["split"],100*row["A_accuracy"],100*row["B_accuracy"],row["delta_accuracy_pp"],row["A_target_gap_mean"],row["B_target_gap_mean"]))
        lines += ["", "## All identities (A -> B)", "",
                  "| Identity / split | Image accuracy | Codeword symbol accuracy | Hamming distance | Exact recovery | Unified accepted identity |",
                  "|---|---:|---:|---:|---|---|"]
        for ra, rb in zip(results[0]["identities"], results[1]["identities"]):
            lines.append("| %s / %s | %.2f%% -> %.2f%% | %.2f%% -> %.2f%% | %d -> %d | %s -> %s | %s -> %s |" %
                         (ra["identity"],ra["split"],100*ra["image_accuracy"],100*rb["image_accuracy"],
                          100*ra["symbol_accuracy"],100*rb["symbol_accuracy"],ra["hamming_distance"],rb["hamming_distance"],
                          ra["exact_codeword_match"],rb["exact_codeword_match"],ra["accepted_identity"],rb["accepted_identity"]))
        lines += ["", "## Focus train pool: actually presented in this stage3 branch", "",
                  "Counts apply to stage3 only, not the parent's earlier training history. All pool images remain in the full position table.", "",
                  "| Identity / position | Presented at least once | Never presented | Presented accuracy A -> B | Never-presented accuracy A -> B |",
                  "|---|---:|---:|---|---|"]
        for ra, rb in zip(results[0]["positions"],results[1]["positions"]):
            if ra["focus"] and ra["split"]=="train":
                ca,cb=ra["pool_presentation_metrics"],rb["pool_presentation_metrics"]
                def display(value):
                    return "null (empty subset)" if value is None else "%.2f%%"%(100*value)
                lines.append("| %s / %d | %d | %d | %s -> %s | %s -> %s |" %
                             (ra["identity"],ra["position"],ca["presented_at_least_once"]["count"],ca["never_presented"]["count"],
                              display(ca["presented_at_least_once"]["accuracy"]),display(cb["presented_at_least_once"]["accuracy"]),
                              display(ca["never_presented"]["accuracy"]),display(cb["never_presented"]["accuracy"])))
        lines += ["", "Clean test accuracy A=%.4f%%, B=%.4f%%." % (100*results[0]["clean_accuracy"],100*results[1]["clean_accuracy"]),
                  "All 48 positions x 2 splits: all_positions.csv. Full votes, codeword recovery/Hamming/unchanged unified decisions and presentation subsets: comparison.json and each branch evaluation/result.json.",
                  "Training totals: 12,000,000 clean + 240,000 watermark presentations; 120,000 optimizer updates. Evaluation: 58,400 image forwards, counted separately."]
        with (out/"report.md").open("x",encoding="utf-8",newline="\n") as f:
            f.write("\n".join(lines)+"\n")
        complete_directory(out,"comparison_complete.json")
    except Exception as exc:
        write_json(out/"comparison_failure.json",dict(passed=False,error=repr(exc)))
        raise


def run_all(args):
    # Separate processes guarantee independent model/optimizer instances and branch startup RNGs.
    pair = Path(args.pair_root).resolve()
    def run(mode, branch=None):
        cmd = [sys.executable,"-B",str(Path(__file__).resolve()),"--mode",mode,"--pair-root",str(pair),"--project-root",args.project_root]
        if args.experiment_root:
            cmd += ["--experiment-root",args.experiment_root]
        if branch:
            cmd += ["--branch",branch]
        subprocess.run(cmd,check=True)
    if pair.exists():
        load_preflight(pair)
    else:
        run("preflight")
    for branch in ("A","B"):
        root = pair/branch
        if root.exists():
            verify_completion(root,"training_complete.json")
            print("Verified complete branch; training skipped: "+branch,flush=True)
        else:
            run("train",branch)
        evaluation = root/"evaluation"
        if evaluation.exists():
            verify_completion(evaluation,"evaluation_complete.json")
        else:
            run("evaluate",branch)
    if (pair/"comparison").exists():
        verify_completion(pair/"comparison","comparison_complete.json")
    else:
        run("compare")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",required=True,choices=("preflight","train","evaluate","compare","all"))
    parser.add_argument("--project-root",default="/root/autodl-tmp/WatermarkNN")
    parser.add_argument("--experiment-root")
    parser.add_argument("--pair-root",required=True)
    parser.add_argument("--branch",choices=("A","B"))
    args = parser.parse_args()
    require(args.mode in ("train", "evaluate", "compare"), "Recovery supports only explicit B/compare; use paired_recovery.py for verification/preparation")
    require(args.branch is not None if args.mode in ("train","evaluate") else args.branch is None, "--branch required only for train/evaluate")
    {"preflight":preflight,"train":train,"evaluate":evaluate,"compare":compare,"all":run_all}[args.mode](args)


if __name__ == "__main__":
    main()
